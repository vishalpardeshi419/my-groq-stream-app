import { getDatabasePool } from "@/lib/database";
import type { Pool, PoolClient } from "pg";

export const ORDER_APPROVAL_TTL_SECONDS = 30 * 60;

export const DEMO_ORDER_STATUSES = [
  "processing",
  "shipped",
  "delivered",
  "cancelled",
  "refunded",
] as const;

export type DemoOrderStatus = (typeof DEMO_ORDER_STATUSES)[number];
export type DemoOrderRecord = {
  orderId: string;
  amount: number;
  currency: string;
  daysSincePurchase: number;
  status: DemoOrderStatus;
  opened: boolean;
  version: number;
};
export type DemoOrderUpdate = Partial<
  Pick<DemoOrderRecord, "status" | "opened">
>;
export type OrderApprovalSnapshot = {
  orderId: string;
  version: number;
  expiresAt: string;
};
type OrderRow = {
  order_id: string;
  amount: string;
  currency: string;
  days_since_purchase: number;
  status: DemoOrderStatus;
  opened: boolean;
  version: number;
};
type OrderResult =
  | { ok: true; order: DemoOrderRecord }
  | { ok: false; code: "not-found"; error: string };
export type OrderUpdateResult =
  | {
      ok: true;
      changed: boolean;
      message: string;
      record: DemoOrderRecord & { recordId: string };
    }
  | { ok: false; code: "not-found" | "conflict" | "expired"; error: string };

function mapOrder(row: OrderRow): DemoOrderRecord {
  return {
    orderId: row.order_id,
    amount: Number(row.amount),
    currency: row.currency,
    daysSincePurchase: row.days_since_purchase,
    status: row.status,
    opened: row.opened,
    version: row.version,
  };
}

function matchesPatch(order: DemoOrderRecord, patch: DemoOrderUpdate) {
  return (
    (patch.status !== undefined || patch.opened !== undefined) &&
    (patch.status === undefined || order.status === patch.status) &&
    (patch.opened === undefined || order.opened === patch.opened)
  );
}

function noOpResult(order: DemoOrderRecord, patch: DemoOrderUpdate): OrderUpdateResult {
  const message =
    patch.status !== undefined && patch.opened === undefined
      ? `Order ${order.orderId} is already ${order.status}. No update was necessary.`
      : patch.opened !== undefined && patch.status === undefined
        ? `Order ${order.orderId} already has opened=${order.opened}. No update was necessary.`
        : `Order ${order.orderId} already matches the requested values. No update was necessary.`;
  return {
    ok: true,
    changed: false,
    message,
    record: { recordId: order.orderId, ...order },
  };
}

export function createOrderStore(pool: Pool = getDatabasePool()) {
  async function getOrder(orderId: string, transaction?: PoolClient): Promise<OrderResult> {
    const result = await (transaction ?? pool).query<OrderRow>(
      `SELECT order_id, amount, currency, days_since_purchase, status, opened, version
       FROM orders WHERE order_id = $1`,
      [orderId],
    );
    return result.rows[0]
      ? { ok: true, order: mapOrder(result.rows[0]) }
      : { ok: false, code: "not-found", error: `Order ${orderId} was not found.` };
  }

  async function listOrders(status?: DemoOrderStatus, transaction?: PoolClient) {
    const result = await (transaction ?? pool).query<OrderRow>(
      `SELECT order_id, amount, currency, days_since_purchase, status, opened, version
       FROM orders WHERE ($1::text IS NULL OR status = $1)
       ORDER BY order_id`,
      [status ?? null],
    );
    return result.rows.map(mapOrder);
  }

  async function checkUpdate(
    orderId: string,
    patch: DemoOrderUpdate,
    transaction?: PoolClient,
  ): Promise<OrderUpdateResult | { ok: true; approvalRequired: true; version: number; expiresAt: string }> {
    const result = await (transaction ?? pool).query<OrderRow & { expires_at: Date }>(
      `SELECT order_id, amount, currency, days_since_purchase, status, opened, version,
              clock_timestamp() + $2 * interval '1 second' AS expires_at
       FROM orders WHERE order_id = $1`,
      [orderId, ORDER_APPROVAL_TTL_SECONDS],
    );
    if (!result.rows[0]) {
      return { ok: false, code: "not-found", error: `Record ${orderId} was not found.` };
    }
    const order = mapOrder(result.rows[0]);
    return matchesPatch(order, patch)
      ? noOpResult(order, patch)
      : {
          ok: true,
          approvalRequired: true,
          version: order.version,
          expiresAt: result.rows[0].expires_at.toISOString(),
        };
  }

  async function executeApprovedUpdate(input: {
    chatId: string;
    approvalId: string;
    orderId: string;
    expectedVersion: number;
    expiresAt: string;
    patch: DemoOrderUpdate;
  }, transaction?: PoolClient): Promise<OrderUpdateResult> {
    const client = transaction ?? await pool.connect();
    try {
      if (!transaction) await client.query("BEGIN");
      await client.query(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        [`${input.chatId}:${input.approvalId}`],
      );
      const previous = await client.query<{
        order_id: string;
        expected_version: number;
        patch_matches: boolean;
        result: OrderUpdateResult;
      }>(
        `SELECT order_id, expected_version, patch = $3::jsonb AS patch_matches, result
         FROM order_approval_executions WHERE chat_id = $1 AND approval_id = $2`,
        [input.chatId, input.approvalId, JSON.stringify(input.patch)],
      );
      if (previous.rows[0]) {
        const saved = previous.rows[0];
        if (
          saved.order_id !== input.orderId ||
          saved.expected_version !== input.expectedVersion ||
          !saved.patch_matches
        ) {
          throw new Error("Approval execution identity does not match.");
        }
        if (!transaction) await client.query("COMMIT");
        return saved.result;
      }

      const selected = await client.query<OrderRow>(
        `SELECT order_id, amount, currency, days_since_purchase, status, opened, version
         FROM orders WHERE order_id = $1 FOR UPDATE`,
        [input.orderId],
      );
      const expiry = await client.query<{ active: boolean }>(
        "SELECT clock_timestamp() < $1::timestamptz AS active",
        [input.expiresAt],
      );
      const order = selected.rows[0] ? mapOrder(selected.rows[0]) : null;
      let result: OrderUpdateResult;
      if (!expiry.rows[0]?.active) {
        result = {
          ok: false,
          code: "expired",
          error: "This approval has expired. Request approval again.",
        };
      } else if (!order) {
        result = {
          ok: false,
          code: "not-found",
          error: `Record ${input.orderId} was not found.`,
        };
      } else if (order.version !== input.expectedVersion) {
        result = {
          ok: false,
          code: "conflict",
          error: "The order changed since approval was requested. Review it and request approval again.",
        };
      } else if (matchesPatch(order, input.patch)) {
        result = noOpResult(order, input.patch);
      } else {
        const updated = await client.query<OrderRow>(
          `UPDATE orders
           SET status = COALESCE($2, status), opened = COALESCE($3, opened),
               version = version + 1, updated_at = now()
           WHERE order_id = $1 AND version = $4
           RETURNING order_id, amount, currency, days_since_purchase, status, opened, version`,
          [
            input.orderId,
            input.patch.status ?? null,
            input.patch.opened ?? null,
            input.expectedVersion,
          ],
        );
        if (!updated.rows[0]) throw new Error("Locked order update failed.");
        const record = mapOrder(updated.rows[0]);
        result = {
          ok: true,
          changed: true,
          message: `Order ${input.orderId} was updated.`,
          record: { recordId: record.orderId, ...record },
        };
      }

      await client.query(
        `INSERT INTO order_approval_executions
          (chat_id, approval_id, order_id, expected_version, patch, result)
         VALUES ($1, $2, $3, $4, $5::jsonb, $6::jsonb)`,
        [
          input.chatId,
          input.approvalId,
          input.orderId,
          input.expectedVersion,
          JSON.stringify(input.patch),
          JSON.stringify(result),
        ],
      );
      if (!transaction) await client.query("COMMIT");
      return result;
    } catch (error) {
      if (!transaction) await client.query("ROLLBACK");
      throw error;
    } finally {
      if (!transaction) client.release();
    }
  }

  return { getOrder, listOrders, checkUpdate, executeApprovedUpdate };
}

export type OrderStore = ReturnType<typeof createOrderStore>;
