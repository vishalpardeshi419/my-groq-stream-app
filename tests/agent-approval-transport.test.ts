import assert from "node:assert/strict";
import test from "node:test";
import type { UIMessage } from "ai";
import {
  claimApprovalDecision,
  getChatRequestFailureMessage,
  getApprovalResponsesForResume,
  shouldSubmitApprovalResumeOnce,
} from "../lib/chat-approval-ui";

type ToolState = "approval-requested" | "approval-responded";

function updatePart(
  id: string,
  state: ToolState,
  approved?: boolean,
  input: unknown = { record_id: "123", patch: { status: "shipped" } },
): UIMessage["parts"][number] {
  return {
    type: "tool-update_record",
    toolCallId: `call-${id}`,
    state,
    input,
    approval:
      state === "approval-responded"
        ? {
            id: `approval-${id}`,
            approved: approved ?? false,
            ...(approved === false ? { reason: "User declined." } : {}),
          }
        : { id: `approval-${id}` },
  } as UIMessage["parts"][number];
}

function assistant(...parts: UIMessage["parts"]): UIMessage {
  return { id: `assistant-${parts.length}`, role: "assistant", parts };
}

const userMessage: UIMessage = {
  id: "user-1",
  role: "user",
  parts: [{ type: "text", text: "Update order 123." }],
};

test("transport: a decision is auto-submitted only after the user has armed the gate", () => {
  const messages = [userMessage, assistant(updatePart("a", "approval-responded", true))];

  assert.equal(shouldSubmitApprovalResumeOnce({ armed: false }, messages), false);

  const gate = { armed: true };
  assert.equal(shouldSubmitApprovalResumeOnce(gate, messages), true);
  assert.equal(gate.armed, false);
});

test("transport: the gate submits exactly once per armed decision", () => {
  const gate = { armed: true };
  const messages = [userMessage, assistant(updatePart("a", "approval-responded", true))];

  assert.equal(shouldSubmitApprovalResumeOnce(gate, messages), true);
  assert.equal(shouldSubmitApprovalResumeOnce(gate, messages), false);
  assert.equal(shouldSubmitApprovalResumeOnce(gate, messages), false);
});

test("transport: with two pending actions the gate waits until both are answered", () => {
  const gate = { armed: true };
  const oneAnswered = [
    userMessage,
    assistant(
      updatePart("a", "approval-responded", true),
      updatePart("b", "approval-requested"),
    ),
  ];
  const bothAnswered = [
    userMessage,
    assistant(
      updatePart("a", "approval-responded", true),
      updatePart("b", "approval-responded", false),
    ),
  ];

  assert.equal(shouldSubmitApprovalResumeOnce(gate, oneAnswered), false);
  assert.equal(gate.armed, true, "the gate stays armed while a decision is outstanding");
  assert.equal(shouldSubmitApprovalResumeOnce(gate, bothAnswered), true);
  assert.equal(gate.armed, false);
});

test("transport: a plain assistant reply with no approval parts never triggers a resume", () => {
  const gate = { armed: true };
  const messages = [
    userMessage,
    assistant({ type: "text", text: "Order 123 is already shipped." }),
  ];

  assert.equal(shouldSubmitApprovalResumeOnce(gate, messages), false);
});

test("transport: approval responses are built from every answered decision, including edited input and reason", () => {
  const edited = { record_id: "123", patch: { opened: true } };
  const messages = [
    userMessage,
    assistant(
      updatePart("a", "approval-responded", true, edited),
      updatePart("b", "approval-responded", false),
    ),
  ];

  assert.deepEqual(getApprovalResponsesForResume(messages), [
    { id: "approval-a", approved: true, input: edited },
    {
      id: "approval-b",
      approved: false,
      reason: "User declined.",
      input: { record_id: "123", patch: { status: "shipped" } },
    },
  ]);
});

test("transport: still-pending approvals are not reported as decisions", () => {
  const messages = [
    userMessage,
    assistant(
      updatePart("a", "approval-responded", true),
      updatePart("b", "approval-requested"),
    ),
  ];

  assert.deepEqual(
    getApprovalResponsesForResume(messages).map(({ id }) => id),
    ["approval-a"],
  );
});

test("transport: a normal user message never carries approval responses", () => {
  const messages = [
    userMessage,
    assistant(updatePart("a", "approval-responded", true)),
    { id: "user-2", role: "user", parts: [{ type: "text", text: "Thanks." }] } as UIMessage,
  ];

  assert.deepEqual(getApprovalResponsesForResume(messages), []);
});

test("transport: approvals answered in an earlier assistant turn are not resubmitted", () => {
  const messages: UIMessage[] = [
    userMessage,
    assistant(updatePart("old", "approval-responded", true)),
    { id: "user-2", role: "user", parts: [{ type: "text", text: "Next question" }] },
    assistant({ type: "text", text: "Order 123 is already shipped." }),
  ];

  assert.deepEqual(getApprovalResponsesForResume(messages), []);
});

test("transport: decisions already submitted are excluded from a later request", () => {
  const messages = [
    userMessage,
    assistant(
      updatePart("a", "approval-responded", true),
      updatePart("b", "approval-responded", false),
    ),
  ];
  const submitted = new Set(["approval-a"]);

  assert.deepEqual(
    getApprovalResponsesForResume(messages, submitted).map(({ id }) => id),
    ["approval-b"],
  );
});

test("transport: each approval ID can be claimed once and independent IDs do not interfere", () => {
  const submitted = new Set<string>();

  assert.equal(claimApprovalDecision(submitted, "approval-a"), true);
  assert.equal(claimApprovalDecision(submitted, "approval-a"), false);
  assert.equal(claimApprovalDecision(submitted, "approval-b"), true);
});

test("transport: ordinary request errors are not mislabeled as approval failures", () => {
  assert.match(
    getChatRequestFailureMessage(false),
    /assistant request failed/,
  );
  assert.doesNotMatch(
    getChatRequestFailureMessage(false),
    /approval decision/,
  );
  assert.match(
    getChatRequestFailureMessage(true),
    /approval decision could not be completed/,
  );
});
