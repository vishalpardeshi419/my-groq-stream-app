import type { DemoOrderRecord, DemoOrderStatus, DemoOrderUpdate, OrderStore } from "../../lib/order-store";
import { enterChatTestOverrides } from "../../lib/chat-test-context";

let order: DemoOrderRecord = {
  orderId: "123",
  amount: 5000,
  currency: "INR",
  daysSincePurchase: 5,
  status: "delivered",
  opened: false,
  version: 0,
};

function publicOrder() {
  const { orderId, amount, currency, daysSincePurchase, status, opened } = order;
  return { orderId, amount, currency, daysSincePurchase, status, opened };
}

export function getOrderDetails(id: string) {
  return id === order.orderId
    ? { ok: true as const, order: publicOrder() }
    : { ok: false as const, error: `Order ${id} was not found.` };
}

export function getRecord(id: string) {
  const result = getOrderDetails(id);
  return result.ok ? { ok: true as const, record: { recordId: id, ...result.order } } : result;
}

export function listRecords(status?: DemoOrderStatus) {
  const records = !status || status === order.status ? [{ recordId: order.orderId, ...publicOrder() }] : [];
  return { ok: true as const, count: records.length, records };
}

export function isRecordUpdateNoop(id: string, patch: DemoOrderUpdate) {
  return id === order.orderId && (patch.status !== undefined || patch.opened !== undefined) &&
    (patch.status === undefined || patch.status === order.status) &&
    (patch.opened === undefined || patch.opened === order.opened);
}

export function updateRecord(id: string, patch: DemoOrderUpdate) {
  if (id !== order.orderId) return { ok: false as const, error: `Record ${id} was not found.` };
  if (isRecordUpdateNoop(id, patch)) {
    const message = patch.status !== undefined && patch.opened === undefined
      ? `Order ${id} is already ${order.status}. No update was necessary.`
      : patch.opened !== undefined && patch.status === undefined
        ? `Order ${id} already has opened=${order.opened}. No update was necessary.`
        : `Order ${id} already matches the requested values. No update was necessary.`;
    return { ok: true as const, changed: false as const, message, record: { recordId: id, ...publicOrder() } };
  }
  order = { ...order, ...patch, version: order.version + 1 };
  return { ok: true as const, changed: true as const, record: { recordId: id, ...publicOrder() } };
}

export function snapshot() {
  return { orderId: order.orderId, version: order.version, expiresAt: new Date(Date.now() + 1800000).toISOString() };
}

export const fixtureStore: OrderStore = {
  async getOrder(id) {
    return id === order.orderId
      ? { ok: true, order: { ...order } }
      : { ok: false, code: "not-found", error: `Order ${id} was not found.` };
  },
  async listOrders(status) {
    return !status || status === order.status ? [{ ...order }] : [];
  },
  async checkUpdate(id, patch) {
    if (id !== order.orderId) return { ok: false, code: "not-found", error: `Record ${id} was not found.` };
    if (!isRecordUpdateNoop(id, patch)) return { ok: true, approvalRequired: true, version: order.version, expiresAt: snapshot().expiresAt };
    const result = updateRecord(id, patch);
    if (!result.ok || result.changed) throw new Error("Expected fixture no-op.");
    return { ...result, record: { ...result.record, version: order.version } };
  },
  async executeApprovedUpdate(input) {
    if (Date.parse(input.expiresAt) <= Date.now()) return { ok: false, code: "expired", error: "This approval has expired. Request approval again." };
    if (input.orderId !== order.orderId) return { ok: false, code: "not-found", error: `Record ${input.orderId} was not found.` };
    if (input.expectedVersion !== order.version) return { ok: false, code: "conflict", error: "The order changed since approval was requested. Review it and request approval again." };
    const result = updateRecord(input.orderId, input.patch);
    if (!result.ok) throw new Error("Fixture order was not found.");
    return {
      ...result,
      message: result.changed ? `Order ${input.orderId} was updated.` : result.message,
      record: { ...result.record, version: order.version },
    };
  },
};

export function installOrderFixture() {
  Object.assign(process.env, { NODE_ENV: "test" });
  enterChatTestOverrides({ orderStore: fixtureStore });
}
