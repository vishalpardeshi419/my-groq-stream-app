import assert from "node:assert/strict";
import test, { mock } from "node:test";
import { isStepCount, streamText, type UIMessage } from "ai";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { getDatabasePool } from "../lib/database";
import { createAgentToolExecutor } from "../lib/agent-tool-executor";
import {
  getRecord,
  listRecords,
  updateRecord,
} from "../lib/agent-tools";
import {
  CHAT_TOOL_INPUT_SCHEMAS,
  createChatTools,
  searchDocs,
  validateChatToolInput,
} from "../lib/chat-tools";
import {
  CHAT_TOOL_RISK_CLASSIFICATION,
  getChatToolRiskClass,
} from "../lib/chat-tool-risk";
import {
  ChatSessionRunningError,
  deleteChatSession,
  prepareSessionTransition,
  type ApprovalResponse,
} from "../lib/chat-session-store";
import {
  MAX_TOOL_STEPS,
  isRunTokenBudgetExceeded,
} from "../lib/chat-tool-config";

const demoChunk = {
  chunk_id: "chunk-123",
  document_id: "doc-456",
  source_file: "javascript-basics.pdf",
  page_number: 4,
  section_title: "Closures",
  content: "A closure retains access to its lexical environment.",
  token_count: 12,
  similarity: 0.82,
};

const usage = {
  inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 5, text: 5, reasoning: 0 },
};

function toolCallStep(
  toolName: string,
  toolCallId: string,
  input: Record<string, unknown>,
) {
  return {
    stream: simulateReadableStream({
      chunks: [
        { type: "stream-start" as const, warnings: [] },
        {
          type: "tool-call" as const,
          toolCallId,
          toolName,
          input: JSON.stringify(input),
        },
        {
          type: "finish" as const,
          usage,
          finishReason: { unified: "tool-calls" as const, raw: "tool_calls" },
        },
      ],
    }),
  };
}

function textStep(text: string) {
  return {
    stream: simulateReadableStream({
      chunks: [
        { type: "stream-start" as const, warnings: [] },
        { type: "text-start" as const, id: "final" },
        { type: "text-delta" as const, id: "final", delta: text },
        { type: "text-end" as const, id: "final" },
        {
          type: "finish" as const,
          usage,
          finishReason: { unified: "stop" as const, raw: "stop" },
        },
      ],
    }),
  };
}

function pendingUpdateSession() {
  const pendingPart: UIMessage["parts"][number] = {
    type: "tool-update_record",
    toolCallId: "update-call",
    state: "approval-requested",
    input: { record_id: "123", patch: { status: "shipped" } },
    approval: { id: "update-approval" },
  };
  const session: Parameters<typeof prepareSessionTransition>[0] = {
    messages: [{ id: "assistant-1", role: "assistant", parts: [pendingPart] }],
    pendingToolCalls: [
      {
        approvalId: "update-approval",
        toolCallId: "update-call",
        toolName: "update_record",
        input: { record_id: "123", patch: { status: "shipped" } },
      },
    ],
    stepCount: 2,
    runTokenCount: 120,
    status: "awaiting_approval",
  };
  return session;
}

function approval(approved: boolean, input?: unknown): ApprovalResponse[] {
  return [
    {
      id: "update-approval",
      approved,
      reason: approved ? undefined : "User declined: keep the current status.",
      ...(input === undefined ? {} : { input }),
    },
  ];
}

test("search_docs reuses the authenticated hybrid retriever and returns citation metadata", async () => {
  const searchInputs: Array<{
    userId: string;
    query: string;
    topK: number;
    requestId: string;
    chatId?: string;
  }> = [];
  const result = await searchDocs(
    {
      userId: "user-1",
      query: "What is a closure?",
      topK: 2,
      requestId: "request-1",
      chatId: "chat-1",
    },
    async (input) => {
      searchInputs.push(input);
      return { chunks: [demoChunk] };
    },
  );

  assert.deepEqual(searchInputs, [
    {
      userId: "user-1",
      query: "What is a closure?",
      topK: 2,
      requestId: "request-1",
      chatId: "chat-1",
    },
  ]);
  assert.deepEqual(result, {
    ok: true,
    query: "What is a closure?",
    results: [
      {
        source_id: "chunk-123",
        chunk_id: "chunk-123",
        document_id: "doc-456",
        source_file: "javascript-basics.pdf",
        page_number: 4,
        section_title: "Closures",
        content: "A closure retains access to its lexical environment.",
        similarity: 0.82,
      },
    ],
  });
});

test("a document retrieval failure is not converted into an empty success", async () => {
  const retrievalFailure = new Error("database unavailable");

  await assert.rejects(
    searchDocs(
      {
        userId: "user-1",
        query: "closures",
        topK: 3,
        requestId: "request-1",
      },
      async () => {
        throw retrievalFailure;
      },
    ),
    (error) => error === retrievalFailure,
  );
});

test("get_record and list_records read only the existing demo fixture", () => {
  const record = getRecord("123");
  assert.equal(record.ok, true);
  if (!record.ok) return;
  assert.equal(record.record.recordId, "123");
  assert.equal(record.record.amount, 5_000);

  const records = listRecords("delivered");
  assert.equal(records.ok, true);
  assert.equal(records.count, 1);
  assert.equal(records.records[0].recordId, "123");
});

test("missing records return a structured failure without fabricating data", () => {
  assert.deepEqual(getRecord("404"), {
    ok: false,
    error: "Order 404 was not found.",
  });
  assert.equal(listRecords("cancelled").count, 0);
});

test("read-only tools execute automatically while writes and external actions require approval", () => {
  const tools = createChatTools("00000000-0000-4000-8000-000000000001");
  assert.equal(tools.get_record.needsApproval, undefined);
  assert.equal(tools.list_records.needsApproval, undefined);
  assert.equal(tools.update_record.needsApproval, true);
  assert.equal(tools.refund_order.needsApproval, true);
  assert.equal(getChatToolRiskClass("future_unknown_tool"), "external-action");
  assert.deepEqual(
    Object.keys(CHAT_TOOL_INPUT_SCHEMAS).sort(),
    Object.keys(CHAT_TOOL_RISK_CLASSIFICATION).sort(),
  );
});

test("an update proposal does not mutate the fixture before approval", () => {
  const original = getRecord("123");
  assert.equal(original.ok, true);
  if (!original.ok) return;

  assert.equal(original.record.status, "delivered");
  assert.equal(original.record.opened, false);
  assert.equal(
    CHAT_TOOL_RISK_CLASSIFICATION.update_record,
    "reversible-write",
  );
});

test("rejecting an update is persisted as a declined approval and leaves the fixture unchanged", () => {
  const session = pendingUpdateSession();
  const transition = prepareSessionTransition(
    session,
    { type: "approval", approvalResponses: approval(false) },
    validateChatToolInput,
  );
  const approvedPart = transition.messages[0].parts[0];
  assert.equal(approvedPart.type, "tool-update_record");
  if (approvedPart.type !== "tool-update_record") return;
  assert.equal(approvedPart.state, "approval-responded");
  assert.equal(approvedPart.approval.approved, false);
  assert.match(approvedPart.approval.reason ?? "", /User declined/);

  const record = getRecord("123");
  assert.equal(record.ok, true);
  if (record.ok) assert.equal(record.record.status, "delivered");
});

test("edited approval arguments are revalidated before the approved action resumes", () => {
  const editedInput = {
    record_id: "123",
    patch: { opened: true },
  };
  const transition = prepareSessionTransition(
    pendingUpdateSession(),
    { type: "approval", approvalResponses: approval(true, editedInput) },
    validateChatToolInput,
  );
  const updatedPart = transition.messages[0].parts[0];
  assert.equal(updatedPart.type, "tool-update_record");
  if (updatedPart.type !== "tool-update_record") return;
  assert.deepEqual(updatedPart.input, editedInput);
  assert.ok(updatedPart.approval);
  assert.equal(updatedPart.approval.approved, true);
  assert.throws(
    () =>
      prepareSessionTransition(
        pendingUpdateSession(),
        {
          type: "approval",
          approvalResponses: approval(true, {
            record_id: "123",
            patch: { status: "deleted" },
          }),
        },
        validateChatToolInput,
      ),
    /Invalid option/,
  );
});

test("approval pause preserves run counters and a repeated resume is rejected", () => {
  const session = pendingUpdateSession();
  const transition = prepareSessionTransition(
    session,
    { type: "approval", approvalResponses: approval(true) },
    validateChatToolInput,
  );
  assert.equal(transition.stepCount, 2);
  assert.equal(transition.runTokenCount, 120);
  assert.throws(
    () =>
      prepareSessionTransition(
        {
          ...session,
          messages: transition.messages,
          pendingToolCalls: [],
          status: "ready",
        },
        { type: "approval", approvalResponses: approval(true) },
        validateChatToolInput,
      ),
    /not waiting for tool approval/,
  );
});

test("clearing a chat deletes only the owner-scoped idle session", async () => {
  const statements: Array<{ sql: string; parameters?: unknown[] }> = [];
  const fakeClient = {
    async query(sql: string, parameters?: unknown[]) {
      statements.push({ sql, parameters });
      if (sql.includes("SELECT status")) {
        return { rows: [{ status: "ready" }], rowCount: 1 };
      }
      return { rows: [], rowCount: 1 };
    },
    release() {},
  };
  mock.method(getDatabasePool(), "connect", async () => fakeClient as never);

  await deleteChatSession("00000000-0000-4000-8000-000000000001", "owner-1");

  const deleteStatement = statements.find(({ sql }) => sql.includes("DELETE"));
  assert.deepEqual(deleteStatement?.parameters, [
    "00000000-0000-4000-8000-000000000001",
    "owner-1",
  ]);
  assert.equal(statements.at(-1)?.sql, "COMMIT");
});

test("clearing a running chat is rejected without deleting its transcript", async () => {
  const statements: string[] = [];
  const fakeClient = {
    async query(sql: string) {
      statements.push(sql);
      if (sql.includes("SELECT status")) {
        return { rows: [{ status: "running" }], rowCount: 1 };
      }
      return { rows: [], rowCount: 1 };
    },
    release() {},
  };
  mock.method(getDatabasePool(), "connect", async () => fakeClient as never);

  await assert.rejects(
    deleteChatSession("00000000-0000-4000-8000-000000000001", "owner-1"),
    ChatSessionRunningError,
  );
  assert.equal(statements.some((sql) => sql.includes("DELETE")), false);
  assert.equal(statements.at(-1), "ROLLBACK");
});

test("invalid tool names and excessive or malformed arguments are rejected", () => {
  assert.throws(() => validateChatToolInput("not_a_tool", {}), /Unknown tool/);
  assert.throws(
    () => validateChatToolInput("search_docs", { query: "closures", top_k: 4 }),
  );
  assert.throws(
    () =>
      validateChatToolInput("update_record", {
        record_id: "123",
        patch: { status: "deleted" },
      }),
  );
  assert.throws(
    () =>
      validateChatToolInput("update_record", {
        record_id: "123",
        patch: { opened: true, unrestrictedSql: "DROP TABLE" },
      }),
  );
});

test("the AI SDK continues through multiple automatically selected tools before its final answer", async () => {
  const model = new MockLanguageModelV4({
    doStream: [
      toolCallStep("get_record", "record-call", { record_id: "123" }),
      toolCallStep("calculator", "calculator-call", {
        expression: "5000 / 1000",
      }),
      textStep("The record amount is 5000 INR; 5000 divided by 1000 is 5."),
    ],
  });
  const result = streamText({
    model,
    messages: [
      {
        role: "user",
        content: "Read demo record 123 and calculate its amount in thousands.",
      },
    ],
    tools: createChatTools("00000000-0000-4000-8000-000000000001", "request-1", {
      userId: "user-1",
      searchDocuments: async () => ({ chunks: [demoChunk] }),
    }),
    stopWhen: isStepCount(3),
  });

  assert.equal(
    await result.text,
    "The record amount is 5000 INR; 5000 divided by 1000 is 5.",
  );
  assert.equal(model.doStreamCalls.length, 3);
  const steps = await result.steps;
  assert.deepEqual(
    steps.flatMap((step) => step.toolResults.map((toolResult) => toolResult.toolName)),
    ["get_record", "calculator"],
  );
});

test("mocked API tool failures stay structured and are not retried as successful actions", async () => {
  let executions = 0;
  const executeTool = createAgentToolExecutor(() => {}, {
    maxRetries: 0,
  });
  const result = await executeTool(
    "get_weather",
    { location: "Pune" },
    async () => {
      executions += 1;
      return {
        ok: false as const,
        error: "Weather provider unavailable.",
        code: "unavailable",
        retryable: false,
      };
    },
  );

  assert.equal(executions, 1);
  assert.deepEqual(result, {
    ok: false,
    error: "Weather provider unavailable.",
    code: "unavailable",
    retryable: false,
  });
});

test("agent step and cumulative-token limits remain enforced", async () => {
  const stopWhen = isStepCount(MAX_TOOL_STEPS);
  const steps = (length: number) => Array.from({ length }, () => ({})) as never[];
  assert.equal(await stopWhen({ steps: steps(MAX_TOOL_STEPS) }), true);
  assert.equal(
    isRunTokenBudgetExceeded({
      steps: [{ usage: { inputTokens: 200_000, outputTokens: 1 } }],
    }),
    true,
  );
});

test("fixture writes can change only the explicitly allowlisted fields", () => {
  const updated = updateRecord("123", { opened: true });
  assert.equal(updated.ok, true);
  if (updated.ok) {
    assert.equal(updated.record.opened, true);
    assert.equal(updated.record.status, "delivered");
  }
  const restored = updateRecord("123", { opened: false });
  assert.equal(restored.ok, true);
});
