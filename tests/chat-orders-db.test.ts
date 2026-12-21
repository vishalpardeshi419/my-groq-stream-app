import assert from "node:assert/strict";
import Module from "node:module";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { spawn, spawnSync } from "node:child_process";
import test, { mock } from "node:test";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { withChatTestOverrides } from "../lib/chat-test-context";
import { getDatabasePool } from "../lib/database";
import { createOrderStore, ORDER_APPROVAL_TTL_SECONDS, type OrderStore } from "../lib/order-store";
import { finishChatRun, releaseFailedChatRun } from "../lib/chat-session-store";
import { STALE_CHAT_RUN_MS } from "../lib/chat-tool-config";
import { createRetrievalTrace } from "../lib/rag/retrieval-trace";

const database = process.env.TEST_DATABASE_URL;
assert.ok(database, "TEST_DATABASE_URL must point to an isolated test database.");
assert.match(new URL(database).pathname, /^\/orders_chat_test_[a-z0-9_]+$/);
process.env.DATABASE_URL = database;
Object.assign(process.env, { NODE_ENV: "test" });

const resolver = Module as unknown as {
  _resolveFilename: (request: string, ...rest: unknown[]) => string;
};
const originalResolve = resolver._resolveFilename;
resolver._resolveFilename = function (request, ...rest) {
  return request === "server-only"
    ? path.join(process.cwd(), "tests/support/server-only.cjs")
    : originalResolve.call(this, request, ...rest);
};
let POST: typeof import("../app/api/chat/route").POST;
let GET: typeof import("../app/api/chat/route").GET;
let DELETE: typeof import("../app/api/chat/route").DELETE;

const pool = getDatabasePool();
const TEST_USER = "chat-db-test-owner";
const OTHER_USER = "chat-db-test-other";
const usage = {
  inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 5, text: 5, reasoning: 0 },
};

function modelFor(calls: Array<{ id: string; input: unknown }>) {
  return new MockLanguageModelV4({
    doStream: [{
      stream: simulateReadableStream({
        chunks: [
          { type: "stream-start" as const, warnings: [] },
          ...calls.map(({ id, input }) => ({
            type: "tool-call" as const,
            toolCallId: id,
            toolName: "update_record",
            input: JSON.stringify(input),
          })),
          { type: "finish" as const, usage, finishReason: { unified: "tool-calls" as const, raw: "tool_calls" } },
        ],
      }),
    }],
  });
}

function answerStream(text: string) {
  return {
    stream: simulateReadableStream({ chunks: [
      { type: "stream-start" as const, warnings: [] },
      { type: "text-start" as const, id: "answer" },
      { type: "text-delta" as const, id: "answer", delta: text },
      { type: "text-end" as const, id: "answer" },
      { type: "finish" as const, usage, finishReason: { unified: "stop" as const, raw: "stop" } },
    ] }),
  };
}

function answerModel(text: string) {
  return new MockLanguageModelV4({ doStream: async () => answerStream(text) });
}

async function post(body: unknown, model = modelFor([]), orderStore?: OrderStore) {
  return withChatTestOverrides({
    model,
    orderStore,
    retrieve: async ({ query }) => ({
      chunks: [],
      trace: createRetrievalTrace({
        originalQuery: query,
        searchQuery: query,
        queryRewritten: false,
        rerankingEnabled: false,
        searchTrace: { vectorCandidates: [], keywordCandidates: [], fusedCandidates: [] },
        finalChunks: [],
      }),
    }),
  }, async () => {
    const response = await POST(new Request("http://localhost/api/chat", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    }));
    return { status: response.status, body: await response.text() };
  });
}

async function cleanup() {
  await pool.query("DELETE FROM chat_agent_sessions");
  await pool.query("DELETE FROM order_approval_executions");
  await pool.query("DELETE FROM orders");
  await pool.query('DELETE FROM "user" WHERE id = ANY($1::text[])', [[TEST_USER, OTHER_USER]]);
}

async function reset() {
  await cleanup();
  await pool.query(
    `INSERT INTO "user" (id, name, email) VALUES ($1, 'Test owner', 'owner@example.test'),
      ($2, 'Other user', 'other@example.test')`,
    [TEST_USER, OTHER_USER],
  );
  await pool.query(
    `INSERT INTO orders (order_id, amount, currency, days_since_purchase, status, opened)
     VALUES ('123', 5000, 'INR', 5, 'delivered', false)`,
  );
}

async function propose(chatId: string, calls: Array<{ id: string; input: unknown }> = [{ id: "update-call", input: { record_id: "123", patch: { opened: true } } }]) {
  const response = await post({
    chatId,
    message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Update order 123 so opened is true." }] },
  }, modelFor(calls));
  assert.equal(response.status, 200, response.body);
  const result = await pool.query("SELECT pending_tool_calls, status FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
  assert.equal(result.rows[0].status, "awaiting_approval", response.body);
  return result.rows[0].pending_tool_calls as Array<{
    approvalId: string;
    toolCallId: string;
    orderSnapshot: { orderId: string; version: number; expiresAt: string };
  }>;
}

async function order() {
  return (await pool.query("SELECT status, opened, version FROM orders WHERE order_id = '123'")).rows[0];
}

test("actual chat route persists approval decisions and order updates", async (t) => {
  try {
    ({ POST, GET, DELETE } = await import("../app/api/chat/route"));
    const { auth } = await import("../lib/auth");
    resolver._resolveFilename = originalResolve;
    let signedInUserId: string | null = TEST_USER;
    mock.method(auth.api, "getSession", (async () =>
      signedInUserId ? { user: { id: signedInUserId } } : null) as never);
    t.afterEach(async () => {
      signedInUserId = TEST_USER;
      await cleanup();
      const { rows } = await pool.query(
        `SELECT EXISTS (SELECT 1 FROM chat_agent_sessions) AS chats,
                EXISTS (SELECT 1 FROM order_approval_executions) AS approvals,
                EXISTS (SELECT 1 FROM orders) AS orders,
                EXISTS (SELECT 1 FROM "user" WHERE id = ANY($1::text[])) AS users`,
        [[TEST_USER, OTHER_USER]],
      );
      assert.deepEqual(rows[0], { chats: false, approvals: false, orders: false, users: false });
    });
    await t.test("authentication protects old anonymous and owner-scoped chats", async () => {
      await reset();
      const oldId = randomUUID();
      const ownerId = randomUUID();
      const unknownId = randomUUID();
      const messages = [{ id: "original", role: "user", parts: [{ type: "text", text: "Private history" }] }];
      await pool.query(
        `INSERT INTO chat_agent_sessions (chat_id, user_id, messages, status)
         VALUES ($1, NULL, $3, 'ready'), ($2, $4, $3, 'ready')`,
        [oldId, ownerId, JSON.stringify(messages), TEST_USER],
      );
      signedInUserId = null;
      for (const chatId of [oldId, ownerId, unknownId]) {
        const url = `http://localhost/api/chat?chatId=${chatId}`;
        for (const response of [
          await GET(new Request(url)),
          await DELETE(new Request(url, { method: "DELETE" })),
          await POST(new Request(url, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({
              chatId, generalMode: true,
              message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello" }] },
            }),
          })),
        ]) {
          assert.equal(response.status, 401);
          assert.deepEqual(await response.json(), { error: "Sign in to use chat." });
        }
      }
      signedInUserId = TEST_USER;
      const own = await GET(new Request(`http://localhost/api/chat?chatId=${ownerId}`));
      assert.deepEqual((await own.json() as { messages: unknown }).messages, messages);
      const legacy = await GET(new Request(`http://localhost/api/chat?chatId=${oldId}`));
      assert.deepEqual((await legacy.json() as { messages: unknown }).messages, []);
      assert.equal((await post({
        chatId: oldId, generalMode: true,
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello" }] },
      }, answerModel("Must not run."))).status, 409);
      signedInUserId = OTHER_USER;
      const other = await GET(new Request(`http://localhost/api/chat?chatId=${ownerId}`));
      assert.deepEqual((await other.json() as { messages: unknown }).messages, []);
      assert.equal((await post({
        chatId: ownerId, generalMode: true,
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello" }] },
      }, answerModel("Must not run."))).status, 409);
      const result = await pool.query(
        "SELECT chat_id, user_id, messages FROM chat_agent_sessions ORDER BY chat_id",
      );
      assert.equal(result.rowCount, 2);
      assert.deepEqual(result.rows.find((row) => row.chat_id === oldId)?.messages, messages);
      assert.deepEqual(result.rows.find((row) => row.chat_id === ownerId)?.messages, messages);
      assert.equal(result.rows.find((row) => row.chat_id === oldId)?.user_id, null);
      assert.equal(result.rows.find((row) => row.chat_id === ownerId)?.user_id, TEST_USER);
    });
    await t.test("the user turn is running before generation and the final answer is saved as ready", { timeout: 10_000 }, async () => {
      await reset();
      const chatId = randomUUID();
      const messageId = randomUUID();
      let markStarted!: () => void;
      let release!: () => void;
      const started = new Promise<void>((resolve) => { markStarted = resolve; });
      const gate = new Promise<void>((resolve) => { release = resolve; });
      const model = new MockLanguageModelV4({
        doStream: async () => {
          markStarted();
          await gate;
          return answerStream("Stored answer.");
        },
      });
      const response = post({
        chatId,
        generalMode: true,
        message: { id: messageId, role: "user", parts: [{ type: "text", text: "Hello" }] },
      }, model);
      try {
        await Promise.race([
          started,
          response.then(() => { throw new Error("The route finished before model generation."); }),
        ]);
        const running = await pool.query(
          "SELECT status, messages FROM chat_agent_sessions WHERE chat_id = $1",
          [chatId],
        );
        assert.equal(running.rows[0].status, "running");
        assert.equal(running.rows[0].messages[0].id, messageId);
      } finally {
        release();
      }
      const result = await response;
      assert.equal(result.status, 200);
      assert.match(result.body, /Stored answer\./);
      const saved = await pool.query(
        "SELECT status, messages FROM chat_agent_sessions WHERE chat_id = $1",
        [chatId],
      );
      assert.equal(saved.rows[0].status, "ready");
      assert.equal(saved.rows[0].messages[0].id, messageId);
      assert.ok(saved.rows[0].messages.some((message: { role: string; parts: Array<{ type: string; text?: string }> }) =>
        message.role === "assistant" && message.parts.some((part) =>
          part.type === "text" && part.text === "Stored answer.")));
    });

    await t.test("a failed final checkpoint releases the session for a second message", { timeout: 10_000 }, async () => {
      await reset();
      const chatId = randomUUID();
      await pool.query(`
        CREATE FUNCTION fail_final_chat_checkpoint() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
          IF OLD.status = 'running' AND NEW.status = 'ready' AND NEW.messages <> OLD.messages
          THEN RAISE EXCEPTION 'injected checkpoint failure'; END IF;
          RETURN NEW;
        END $$;
        CREATE TRIGGER fail_final_chat_checkpoint BEFORE UPDATE ON chat_agent_sessions
        FOR EACH ROW EXECUTE FUNCTION fail_final_chat_checkpoint();
      `);
      try {
        const first = await post({
          chatId,
          generalMode: true,
          message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello" }] },
        }, answerModel("First answer."));
        assert.equal(first.status, 200);
        assert.match(first.body, /First answer\./);
        assert.match(first.body, /could not be confirmed as saved/i);
        assert.doesNotMatch(first.body, /injected checkpoint failure/);
        const saved = await pool.query("SELECT status, messages FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
        assert.equal(saved.rows[0].status, "ready");
        assert.equal(saved.rows[0].messages.length, 1);
      } finally {
        await pool.query("DROP TRIGGER fail_final_chat_checkpoint ON chat_agent_sessions");
        await pool.query("DROP FUNCTION fail_final_chat_checkpoint()");
      }
      const second = await post({
        chatId,
        generalMode: true,
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello again" }] },
      }, answerModel("Second answer."));
      assert.equal(second.status, 200);
      assert.match(second.body, /Second answer\./);
      const saved = await pool.query("SELECT status, messages FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
      assert.equal(saved.rows[0].status, "ready");
      assert.match(JSON.stringify(saved.rows[0].messages), /Second answer\./);
    });

    await t.test("a stale running session recovers after five minutes and rejects late writes", { timeout: 10_000 }, async () => {
      await reset();
      const chatId = randomUUID();
      const oldMessageId = randomUUID();
      await pool.query(
        `INSERT INTO chat_agent_sessions (chat_id, messages, status, updated_at, user_id)
         VALUES ($1, $2, 'running', now() - ($3 * interval '1 millisecond'), $4)`,
        [chatId, JSON.stringify([{ id: oldMessageId, role: "user", parts: [{ type: "text", text: "Earlier question" }] }]), STALE_CHAT_RUN_MS - 10_000, TEST_USER],
      );
      const next = {
        chatId,
        generalMode: true,
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello again" }] },
      };
      assert.equal((await post(next, answerModel("Must not run."))).status, 409);
      await pool.query(
        "UPDATE chat_agent_sessions SET updated_at = now() - ($2 * interval '1 millisecond') WHERE chat_id = $1",
        [chatId, STALE_CHAT_RUN_MS + 1_000],
      );
      const model = new MockLanguageModelV4({
        doStream: async () => {
          await releaseFailedChatRun(chatId, TEST_USER, oldMessageId);
          await assert.rejects(finishChatRun({
            chatId, userId: TEST_USER, runMessageId: oldMessageId,
            messages: [{ id: randomUUID(), role: "assistant", parts: [{ type: "text", text: "Stale answer." }] }],
            stepCount: 1, runTokenCount: 0,
          }), /checkpoint could not be saved/);
          assert.equal((await pool.query("SELECT status FROM chat_agent_sessions WHERE chat_id = $1", [chatId])).rows[0].status, "running");
          return answerStream("Recovered answer.");
        },
      });
      const result = await post(next, model);
      assert.equal(result.status, 200);
      assert.match(result.body, /Recovered answer\./);
      const saved = await pool.query("SELECT status, messages FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
      assert.equal(saved.rows[0].status, "ready");
      assert.match(JSON.stringify(saved.rows[0].messages), /Recovered answer\./);
      assert.doesNotMatch(JSON.stringify(saved.rows[0].messages), /Stale answer\./);
    });

    await t.test("approval checkpoints a snapshot and updates exactly once", async () => {
      await reset();
      const chatId = randomUUID();
      const started = Date.now();
      const pending = await propose(chatId);
      assert.equal(pending[0].orderSnapshot.orderId, "123");
      assert.equal(pending[0].orderSnapshot.version, 0);
      const expiresAt = Date.parse(pending[0].orderSnapshot.expiresAt);
      const ttlMs = ORDER_APPROVAL_TTL_SECONDS * 1000;
      assert.ok(expiresAt >= started + ttlMs - 1000 && expiresAt <= Date.now() + ttlMs + 1000);
      assert.deepEqual(await order(), { status: "delivered", opened: false, version: 0 });
      const decision = { chatId, approvalResponses: [{ id: pending[0].approvalId, approved: true }] };
      const result = await post(decision);
      assert.equal(result.status, 200, result.body);
      const saved = await pool.query("SELECT status, messages, pending_tool_calls FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
      assert.equal(saved.rows[0].status, "ready");
      assert.deepEqual(saved.rows[0].pending_tool_calls, []);
      assert.match(JSON.stringify(saved.rows[0].messages), /output-available/);
      assert.deepEqual(await order(), { status: "delivered", opened: true, version: 1 });
      assert.equal((await post(decision)).status, 409);
      assert.equal((await order()).version, 1);
    });

    await t.test("missing and no-op updates do not request approval", async () => {
      await reset();
      const missing = await post({
        chatId: randomUUID(),
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Update demo order 999 to shipped." }] },
      });
      assert.equal(missing.status, 200, missing.body);
      assert.match(missing.body, /Order 999 was not found/);
      assert.doesNotMatch(missing.body, /tool-approval-request/);
      const noOpChat = randomUUID();
      const noOp = await post({
        chatId: noOpChat,
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Update order 123 so opened is false." }] },
      }, modelFor([{ id: "noop", input: { record_id: "123", patch: { opened: false } } }]));
      assert.equal(noOp.status, 200, noOp.body);
      assert.doesNotMatch(noOp.body, /tool-approval-request/);
      assert.deepEqual(await order(), { status: "delivered", opened: false, version: 0 });
    });

    await t.test("rejection and edited target never write", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      const retarget = await post({ chatId, approvalResponses: [{
        id: pending[0].approvalId, approved: true,
        input: { record_id: "456", patch: { opened: true } },
      }] });
      assert.equal(retarget.status, 409, retarget.body);
      const rejected = await post({ chatId, approvalResponses: [{ id: pending[0].approvalId, approved: false }] });
      assert.equal(rejected.status, 200, rejected.body);
      assert.match(rejected.body, /rejected/i);
      assert.equal((await order()).version, 0);
    });

    await t.test("same-order edits execute and stale approvals do not", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      const edited = await post({ chatId, approvalResponses: [{
        id: pending[0].approvalId, approved: true,
        input: { record_id: "123", patch: { status: "shipped" } },
      }] });
      assert.equal(edited.status, 200, edited.body);
      assert.deepEqual(await order(), { status: "shipped", opened: false, version: 1 });
      await reset();
      const staleId = randomUUID();
      const stale = await propose(staleId);
      await pool.query("UPDATE orders SET status = 'shipped', version = version + 1 WHERE order_id = '123'");
      const result = await post({ chatId: staleId, approvalResponses: [{ id: stale[0].approvalId, approved: true }] });
      assert.match(result.body, /changed since approval/i);
      assert.deepEqual(await order(), { status: "shipped", opened: false, version: 1 });
    });

    await t.test("expired approval is rejected without a write", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      await pool.query(
        `UPDATE chat_agent_sessions
         SET pending_tool_calls = jsonb_set(pending_tool_calls, '{0,orderSnapshot,expiresAt}', to_jsonb($2::text))
         WHERE chat_id = $1`,
        [chatId, new Date(Date.now() - 1000).toISOString()],
      );
      const result = await post({ chatId, approvalResponses: [{ id: pending[0].approvalId, approved: true }] });
      assert.equal(result.status, 200, result.body);
      assert.match(result.body, /expired/i);
      assert.deepEqual(await order(), { status: "delivered", opened: false, version: 0 });
    });

    await t.test("multiple same-order approvals are applied within one transaction", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId, [
        { id: "first", input: { record_id: "123", patch: { opened: true } } },
        { id: "second", input: { record_id: "123", patch: { status: "shipped" } } },
      ]);
      assert.equal(pending.length, 2);
      const result = await post({
        chatId,
        approvalResponses: pending.map(({ approvalId }) => ({ id: approvalId, approved: true })),
      });
      assert.equal(result.status, 200, result.body);
      assert.deepEqual(await order(), { status: "shipped", opened: true, version: 2 });
    });

    await t.test("concurrent approvals cannot overwrite one another", async () => {
      await reset();
      const firstId = randomUUID();
      const secondId = randomUUID();
      const first = await propose(firstId);
      const second = await propose(secondId);
      const responses = await Promise.all([
        post({ chatId: firstId, approvalResponses: [{ id: first[0].approvalId, approved: true }] }),
        post({ chatId: secondId, approvalResponses: [{ id: second[0].approvalId, approved: true }] }),
      ]);
      assert.ok(responses.every((response) => response.status === 200));
      assert.equal(responses.filter((response) => /changed since approval/i.test(response.body)).length, 1);
      assert.equal((await order()).version, 1);
    });

    await t.test("interruption before checkpoint rolls back and permits a retry", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      await pool.query(`
        CREATE FUNCTION fail_approval_checkpoint() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
          IF NEW.status = 'ready' THEN RAISE EXCEPTION 'injected checkpoint failure'; END IF;
          RETURN NEW;
        END $$;
        CREATE TRIGGER fail_approval_checkpoint BEFORE UPDATE ON chat_agent_sessions
        FOR EACH ROW EXECUTE FUNCTION fail_approval_checkpoint();
      `);
      const decision = { chatId, approvalResponses: [{ id: pending[0].approvalId, approved: true }] };
      try {
        const interrupted = await post(decision);
        assert.notEqual(interrupted.status, 200);
        assert.doesNotMatch(interrupted.body, /injected checkpoint failure/);
        assert.equal((await order()).version, 0);
        const saved = await pool.query("SELECT status FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
        assert.equal(saved.rows[0].status, "awaiting_approval");
      } finally {
        await pool.query("DROP TRIGGER fail_approval_checkpoint ON chat_agent_sessions");
        await pool.query("DROP FUNCTION fail_approval_checkpoint()");
      }
      const retried = await post(decision);
      assert.equal(retried.status, 200, retried.body);
      assert.equal((await order()).version, 1);
    });

    await t.test("an execution exception after a write rolls back the transaction", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      const real = createOrderStore(pool);
      const failing: OrderStore = {
        ...real,
        async executeApprovedUpdate(input, transaction) {
          await real.executeApprovedUpdate(input, transaction);
          throw new Error("private injected failure");
        },
      };
      const decision = { chatId, approvalResponses: [{ id: pending[0].approvalId, approved: true }] };
      const response = await post(decision, modelFor([]), failing);
      assert.notEqual(response.status, 200);
      assert.doesNotMatch(response.body, /private injected failure/);
      assert.equal((await order()).version, 0);
      assert.equal((await post(decision)).status, 200);
      assert.equal((await order()).version, 1);
    });

    await t.test("approval and order persist across application processes", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      const runProcess = (approvalId?: string) => {
        const result = spawnSync(process.execPath, [
          "--import", "tsx",
          "tests/support/order-chat-process.ts",
          chatId,
          ...(approvalId ? [approvalId] : []),
        ], { env: process.env, encoding: "utf8" });
        assert.equal(result.status, 0, `${result.stdout}\n${result.stderr}`);
        const match = result.stdout.match(/RESTART_RESULT (.+)/);
        assert.ok(match, result.stdout);
        return JSON.parse(match[1]) as { ok: boolean; record: { opened: boolean } };
      };
      assert.equal(runProcess(pending[0].approvalId).record.opened, true);
      assert.equal(runProcess().record.opened, true);
      assert.equal((await order()).version, 1);
    });

    await t.test("a killed approval process rolls back and can be retried", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      const locker = await pool.connect();
      const childDatabase = new URL(database);
      const applicationName = `approval_kill_${randomUUID().replaceAll("-", "")}`;
      childDatabase.searchParams.set("application_name", applicationName);
      let child: ReturnType<typeof spawn> | undefined;
      try {
        await locker.query("BEGIN");
        await locker.query("SELECT order_id FROM orders WHERE order_id = '123' FOR UPDATE");
        child = spawn(process.execPath, [
          "--import", "tsx",
          "tests/support/order-chat-process.ts",
          chatId,
          pending[0].approvalId,
        ], {
          env: { ...process.env, DATABASE_URL: childDatabase.toString() },
          stdio: "ignore",
        });
        const exited = new Promise<void>((resolve, reject) => {
          child!.once("exit", () => resolve());
          child!.once("error", reject);
        });
        let waiting = false;
        for (let attempt = 0; attempt < 100; attempt += 1) {
          const activity = await pool.query(
            `SELECT 1 FROM pg_stat_activity
             WHERE application_name = $1 AND wait_event_type = 'Lock'
               AND query LIKE '%FOR UPDATE%'`,
            [applicationName],
          );
          if (activity.rowCount) {
            waiting = true;
            break;
          }
          await new Promise((resolve) => setTimeout(resolve, 50));
        }
        assert.ok(waiting, "The child did not reach the locked order.");
        child.kill("SIGKILL");
        await exited;
        await locker.query("ROLLBACK");
        const session = await pool.query("SELECT status FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
        assert.equal(session.rows[0].status, "awaiting_approval");
        assert.equal((await order()).version, 0);
        const retried = await post({ chatId, approvalResponses: [{ id: pending[0].approvalId, approved: true }] });
        assert.equal(retried.status, 200, retried.body);
        assert.equal((await order()).version, 1);
      } finally {
        if (child && child.exitCode === null && child.signalCode === null) child.kill("SIGKILL");
        await locker.query("ROLLBACK");
        locker.release();
      }
    });
  } finally {
    resolver._resolveFilename = originalResolve;
    mock.restoreAll();
    await pool.end();
  }
});
