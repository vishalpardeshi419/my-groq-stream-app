
import assert from "node:assert/strict";
import test from "node:test";
import type { UIMessage } from "ai";
import type { PoolClient } from "pg";

import {
  createChatTools,
  validateChatToolInput,
} from "../lib/chat-tools";

import {
  getRecord,
  updateRecord,
  installOrderFixture,
  snapshot,
} from "./support/order-fixture";

import {
  prepareSessionTransition,
  type ApprovalResponse,
} from "../lib/chat-session-store";

const chatId = "00000000-0000-4000-8000-000000000001";
installOrderFixture();

const updateInput = {
  record_id: "123",
  patch: { opened: true },
};

function createPendingSession() {
  const pendingPart: UIMessage["parts"][number] = {
    type: "tool-update_record",
    toolCallId: "update-call",
    state: "approval-requested",
    input: updateInput,
    approval: { id: "update-approval" },
  };

  return {
    messages: [
      {
        id: "assistant-1",
        role: "assistant" as const,
        parts: [pendingPart],
      },
    ],
    pendingToolCalls: [
      {
        approvalId: "update-approval",
        toolCallId: "update-call",
        toolName: "update_record",
        input: updateInput,
        orderSnapshot: snapshot(),
      },
    ],
    stepCount: 2,
    runTokenCount: 120,
    status: "awaiting_approval" as const,
  };
}

function approvalResponse(approved: boolean): ApprovalResponse[] {
  return [
    {
      id: "update-approval",
      approved,
      reason: approved ? undefined : "User declined the update.",
    },
  ];
}

test(
  "approval gate prevents execution before approval and prevents duplicate execution",
  async () => {
    const tools = createChatTools(chatId, undefined, {
      approvedOrderUpdates: new Map([["update-call", {
        approvalId: "update-approval",
        snapshot: snapshot(),
      }]]),
      approvalTransaction: {} as PoolClient,
    });
    const updateTool = tools.update_record;

    assert.equal(
      typeof updateTool.needsApproval === "function"
        ? await updateTool.needsApproval(updateInput, {} as never)
        : updateTool.needsApproval,
      true,
    );
    assert.equal(
      typeof updateTool.needsApproval === "function"
        ? await updateTool.needsApproval({
            record_id: "123",
            patch: { opened: false },
          }, {} as never)
        : updateTool.needsApproval,
      false,
    );

    const original = getRecord("123");
    assert.equal(original.ok, true);

    if (!original.ok) {
      throw new Error("Expected demo record 123 to exist.");
    }

    assert.equal(original.record.opened, false);

    let executionCount = 0;

    const executeOnlyIfApproved = async (
      messages: UIMessage[],
    ) => {
      const part = messages[0].parts[0];

      assert.equal(part.type, "tool-update_record");

      if (part.type !== "tool-update_record") {
        throw new Error("Expected an update_record tool part.");
      }

      // A declined or unapproved action must never execute.
      if (part.approval?.approved !== true) {
        return;
      }

      const execute = updateTool.execute;
      assert.ok(execute, "update_record must have an execute function");

      executionCount += 1;

      return execute(
        part.input as typeof updateInput,
        {
          toolCallId: "update-call",
          messages: [],
          abortSignal: new AbortController().signal,
        } as never,
      );
    };

    try {
      // 1. Reject the action.
      const rejectedTransition = prepareSessionTransition(
        createPendingSession(),
        {
          type: "approval",
          approvalResponses: approvalResponse(false),
        },
        validateChatToolInput,
      );

      await executeOnlyIfApproved(rejectedTransition.messages);

      assert.equal(executionCount, 0);

      const afterRejection = getRecord("123");
      assert.equal(afterRejection.ok, true);

      if (afterRejection.ok) {
        assert.equal(afterRejection.record.opened, false);
      }

      // 2. Approve the action.
      const approvedTransition = prepareSessionTransition(
        createPendingSession(),
        {
          type: "approval",
          approvalResponses: approvalResponse(true),
        },
        validateChatToolInput,
      );

      await executeOnlyIfApproved(approvedTransition.messages);

      assert.equal(executionCount, 1);

      const afterApproval = getRecord("123");
      assert.equal(afterApproval.ok, true);

      if (afterApproval.ok) {
        assert.equal(afterApproval.record.opened, true);
      }

      // 3. A repeated approval must be rejected.
      const completedSession = {
        ...createPendingSession(),
        messages: approvedTransition.messages,
        pendingToolCalls: [],
        status: "ready" as const,
      };

      assert.throws(
        () =>
          prepareSessionTransition(
            completedSession,
            {
              type: "approval",
              approvalResponses: approvalResponse(true),
            },
            validateChatToolInput,
          ),
        /not waiting for tool approval/,
      );

      // No second execution.
      assert.equal(executionCount, 1);
    } finally {
      // Restore the shared demo fixture for other tests.
      updateRecord("123", { opened: false });
    }
  },
);

test("updating a missing record does not request approval and returns not found", async () => {
  const updateTool = createChatTools(chatId).update_record;
  const missingRecordInput = {
    record_id: "999",
    patch: { status: "shipped" as const },
  };
  const execute = updateTool.execute;
  assert.ok(execute);

  assert.equal(
    typeof updateTool.needsApproval === "function"
      ? await updateTool.needsApproval(missingRecordInput, {} as never)
      : updateTool.needsApproval,
    false,
  );

  const result = await execute(missingRecordInput, {
    toolCallId: "missing-record-update",
    messages: [],
    abortSignal: new AbortController().signal,
  } as never);

  assert.deepEqual(result, {
    ok: false,
    error: "Record 999 was not found.",
    retryable: false,
    code: "tool-error",
  });
  assert.equal(getRecord("999").ok, false);
});
