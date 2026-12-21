import assert from "node:assert/strict";
import test from "node:test";
import type { UIMessage } from "ai";
import { createChatTools, validateChatToolInput } from "../lib/chat-tools";
import { prepareSessionTransition } from "../lib/chat-session-store";
import { fixtureStore, getRecord, updateRecord } from "./support/order-fixture";

test("order approval snapshots reject missing metadata and changed targets", async () => {
  const input = { record_id: "123", patch: { opened: true } };
  const part: UIMessage["parts"][number] = {
    type: "tool-update_record",
    toolCallId: "call",
    state: "approval-requested",
    input,
    approval: { id: "approval" },
  };
  const call = { toolCallId: "call", approvalId: "approval", toolName: "update_record", input };
  const session = {
    messages: [{ id: "assistant", role: "assistant" as const, parts: [part] }],
    pendingToolCalls: [call],
    status: "awaiting_approval" as const,
    stepCount: 1,
    runTokenCount: 0,
  };
  const decide = (edited?: unknown) => ({
    type: "approval" as const,
    approvalResponses: [{ id: "approval", approved: true, input: edited }],
  });

  test("a no-op that becomes actionable cannot write without approval", async () => {
    const tools = createChatTools("00000000-0000-4000-8000-000000000001", undefined, { orderStore: fixtureStore });
    const input = { record_id: "123", patch: { opened: false } };
    const options = { toolCallId: "race", messages: [], context: {} };
    const gate = tools.update_record.needsApproval;
    assert.equal(typeof gate, "function");
    if (typeof gate !== "function") throw new Error("Missing approval gate.");
    assert.equal(await gate(input, options), false);
    try {
      assert.ok(updateRecord("123", { opened: true }).ok);
      const execute = tools.update_record.execute;
      assert.ok(execute);
      const output = await execute(input, options);
      assert.ok(output && "code" in output);
      assert.equal(output.code, "approval-required");
      const current = getRecord("123");
      assert.ok(current.ok);
      assert.equal(current.record.opened, true);
    } finally {
      updateRecord("123", { opened: false });
    }
  });

  test("order database failures do not expose internal error messages", async () => {
    const tools = createChatTools("00000000-0000-4000-8000-000000000001", undefined, {
      orderStore: {
        ...fixtureStore,
        async getOrder() {
          throw new Error("private database detail");
        },
      },
    });
    assert.ok(tools.get_record.execute);
    const result = await tools.get_record.execute(
      { record_id: "123" },
      { toolCallId: "read-failure", messages: [], context: {} },
    );
    assert.ok(result && "ok" in result && !result.ok && "error" in result);
    assert.match(result.error, /temporarily unavailable/);
    assert.doesNotMatch(result.error, /private database detail/);
  });
  assert.throws(() => prepareSessionTransition(session, decide(), validateChatToolInput), /new approval/);
  const withSnapshot = {
    ...session,
    pendingToolCalls: [{
      ...call,
      orderSnapshot: { orderId: "123", version: 3, expiresAt: new Date(Date.now() + 1800000).toISOString() },
    }],
  };
  assert.throws(
    () => prepareSessionTransition(withSnapshot, decide({ record_id: "456", patch: { opened: true } }), validateChatToolInput),
    /new approval/,
  );
  const edited = await prepareSessionTransition(
    withSnapshot,
    decide({ record_id: "123", patch: { status: "shipped" } }),
    validateChatToolInput,
  );
  assert.equal(edited.pendingToolCalls?.[0].orderSnapshot?.version, 3);
});
