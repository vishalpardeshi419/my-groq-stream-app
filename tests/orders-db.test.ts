import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { Pool } from "pg";
import { createOrderStore, ORDER_APPROVAL_TTL_SECONDS } from "../lib/order-store";
import { createChatTools } from "../lib/chat-tools";

test("isolated PostgreSQL preserves orders and serializes approved updates", async () => {
  const connectionString = process.env.TEST_DATABASE_URL;
  assert.ok(connectionString, "TEST_DATABASE_URL must point to an isolated test database.");
  const schema = `orders_test_${randomUUID().replaceAll("-", "")}`;
  const admin = new Pool({ connectionString, max: 1 });
  let first: Pool | undefined;
  let second: Pool | undefined;
  let schemaCreated = false;
  try {
    await admin.query(`CREATE SCHEMA "${schema}"`);
    schemaCreated = true;
    const options = `-c search_path=${schema}`;
    first = new Pool({ connectionString, options, max: 1, connectionTimeoutMillis: 1000 });
    second = new Pool({ connectionString, options, max: 2 });
    const migration = await readFile("migrations/006_orders.sql", "utf8");
    await first.query(migration);
    await first.query(
      `INSERT INTO orders (order_id, amount, currency, days_since_purchase, status, opened)
       VALUES ($1, $2, $3, $4, $5, $6)`,
      ["123", 5000, "INR", 5, "delivered", false],
    );
    const a = createOrderStore(first);
    const b = createOrderStore(second);
    const tools = createChatTools(randomUUID(), "postgres-order-test", { orderStore: a });
    const toolOptions = { toolCallId: "read-order", messages: [], context: {} };
    assert.ok(tools.get_record.execute);
    const record = await tools.get_record.execute({ record_id: "123" }, toolOptions);
    assert.ok(record && "ok" in record && record.ok && "record" in record);
    assert.equal(record.record.amount, 5000);
    assert.ok(tools.list_records.execute);
    const list = await tools.list_records.execute({ status: "delivered" }, toolOptions);
    assert.ok(list && "ok" in list && list.ok && "count" in list);
    assert.equal(list.count, 1);
    assert.ok(tools.get_order_details.execute);
    const missing = await tools.get_order_details.execute({ orderId: "999" }, toolOptions);
    assert.ok(missing && "ok" in missing && !missing.ok);
    const initial = await a.getOrder("123");
    assert.equal(initial.ok, true);
    if (!initial.ok) throw new Error("Test order missing.");
    assert.equal(initial.order.status, "delivered");
    assert.equal((await a.listOrders("delivered")).length, 1);
    assert.equal((await a.getOrder("999")).ok, false);
    const transaction = await first.connect();
    try {
      await transaction.query("BEGIN");
      const approvalTools = createChatTools(randomUUID(), "transaction-test", {
        orderStore: a,
        approvalTransaction: transaction,
        approvedOrderUpdates: new Map([["update-call", {
          approvalId: "rollback-approval",
          snapshot: {
            orderId: "123",
            version: initial.order.version,
            expiresAt: new Date(Date.now() + 1800000).toISOString(),
          },
        }]]),
      });
      assert.ok(approvalTools.get_record.execute);
      const transactionalRead = await approvalTools.get_record.execute({ record_id: "123" }, toolOptions);
      assert.ok(transactionalRead && "ok" in transactionalRead && transactionalRead.ok);
      assert.ok(approvalTools.list_records.execute);
      const transactionalList = await approvalTools.list_records.execute({ status: "delivered" }, toolOptions);
      assert.ok(transactionalList && "ok" in transactionalList && transactionalList.ok);
      assert.ok(approvalTools.refund_order.execute);
      const refund = await approvalTools.refund_order.execute({ orderId: "123", amount: 5000 }, toolOptions);
      assert.ok(refund && "ok" in refund && refund.ok);
      assert.ok(approvalTools.update_record.execute);
      const updated = await approvalTools.update_record.execute(
        { record_id: "123", patch: { opened: true } },
        { toolCallId: "update-call", messages: [], context: {} },
      );
      assert.ok(updated && "ok" in updated && updated.ok && "changed" in updated && updated.changed);
      assert.deepEqual(await b.getOrder("123"), initial);
      await transaction.query("ROLLBACK");
      assert.deepEqual(await b.getOrder("123"), initial);
    } finally {
      transaction.release();
    }
    const noOp = await a.checkUpdate("123", { status: "delivered" });
    assert.ok(noOp.ok && "changed" in noOp);
    assert.equal(noOp.changed, false);
    const beforeCheck = await first.query<{ now: Date }>("SELECT clock_timestamp() AS now");
    const checked = await a.checkUpdate("123", { status: "shipped" });
    const afterCheck = await first.query<{ now: Date }>("SELECT clock_timestamp() AS now");
    assert.ok(checked.ok && "approvalRequired" in checked);
    const expiresAt = Date.parse(checked.expiresAt);
    const ttlMs = ORDER_APPROVAL_TTL_SECONDS * 1000;
    assert.ok(expiresAt >= beforeCheck.rows[0].now.getTime() + ttlMs - 1);
    assert.ok(expiresAt <= afterCheck.rows[0].now.getTime() + ttlMs + 1);

    const approval = {
      chatId: randomUUID(),
      approvalId: "approval-1",
      orderId: "123",
      expectedVersion: initial.order.version,
      expiresAt: new Date(Date.now() + 30 * 60 * 1000).toISOString(),
      patch: { status: "shipped" as const },
    };
    const expired = await a.executeApprovedUpdate({
      ...approval,
      approvalId: "expired-approval",
      expiresAt: new Date(Date.now() - 1000).toISOString(),
    });

    assert.ok(!expired.ok);
    assert.equal(expired.code, "expired");
    assert.deepEqual(await a.getOrder("123"), initial);
    const lock = await first.connect();
    try {
      await lock.query("BEGIN");
      await lock.query("SELECT order_id FROM orders WHERE order_id = $1 FOR UPDATE", ["123"]);
      const { rows } = await lock.query<{ expires_at: Date }>(
        "SELECT clock_timestamp() + interval '100 milliseconds' AS expires_at",
      );
      const waiting = b.executeApprovedUpdate({
        ...approval,
        approvalId: "expired-while-waiting",
        expiresAt: rows[0].expires_at.toISOString(),
      });
      await new Promise((resolve) => setTimeout(resolve, 200));
      await lock.query("COMMIT");
      const result = await waiting;
      assert.ok(!result.ok);
      assert.equal(result.code, "expired");
      assert.deepEqual(await b.getOrder("123"), initial);
    } finally {
      await lock.query("ROLLBACK");
      lock.release();
    }
    const [approved, repeated] = await Promise.all([
      a.executeApprovedUpdate(approval),
      b.executeApprovedUpdate(approval),
    ]);
    assert.deepEqual(repeated, approved);
    assert.ok(approved.ok && approved.changed);
    const shipped = await b.getOrder("123");
    assert.ok(shipped.ok);
    assert.equal(shipped.order.status, "shipped");
    assert.equal(shipped.order.version, initial.order.version + 1);
    const conflict = await b.executeApprovedUpdate({
      ...approval,
      approvalId: "stale-approval",
      patch: { status: "cancelled" },
    });
    assert.equal(conflict.ok, false);
    if (!conflict.ok) assert.equal(conflict.code, "conflict");
    const competingApprovals = await Promise.all([
      a.executeApprovedUpdate({
        ...approval,
        approvalId: "competing-1",
        expectedVersion: shipped.order.version,
        patch: { status: "cancelled" },
      }),
      b.executeApprovedUpdate({
        ...approval,
        approvalId: "competing-2",
        expectedVersion: shipped.order.version,
        patch: { status: "processing" },
      }),
    ]);
    assert.equal(competingApprovals.filter((result) => result.ok).length, 1);
    assert.equal(
      competingApprovals.filter(
        (result) => !result.ok && result.code === "conflict",
      ).length,
      1,
    );
    const latest = await b.getOrder("123");
    assert.ok(latest.ok);
    assert.equal(latest.order.version, shipped.order.version + 1);
    await first.end();
    first = undefined;
    const afterReconnect = new Pool({ connectionString, options, max: 1 });
    try {
      const persisted = await createOrderStore(afterReconnect).getOrder("123");
      assert.ok(persisted.ok);
      assert.equal(persisted.order.status, latest.order.status);
    } finally {
      await afterReconnect.end();
    }
  } finally {
    await first?.end();
    await second?.end();
    if (schemaCreated) await admin.query(`DROP SCHEMA "${schema}" CASCADE`);
    await admin.end();
  }
});
