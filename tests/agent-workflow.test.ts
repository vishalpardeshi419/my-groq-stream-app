import assert from "node:assert/strict";
import test, { mock } from "node:test";
import { isStepCount, streamText, type UIMessage } from "ai";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import type { PoolClient } from "pg";
import { getDatabasePool } from "../lib/database";
import { createAgentToolExecutor } from "../lib/agent-tool-executor";
import {
  getRecord,
  isRecordUpdateNoop,
  updateRecord,
  installOrderFixture,
  fixtureStore,
  snapshot,
} from "./support/order-fixture";
import {
  getOrderDetails as readOrderDetails,
  getRecord as readRecord,
  listRecords as readRecords,
} from "../lib/agent-tools";
import {
  CHAT_TOOL_INPUT_SCHEMAS,
  buildMixedDocumentWeatherInstructions,
  buildMixedDocumentWeatherTaskMessage,
  createChatTools,
  getRequiredMixedDocumentWeatherToolChoice,
  getRequiredInitialToolChoice,
  searchDocs,
  validateChatToolInput,
} from "../lib/chat-tools";
import { resolveApprovalResume } from "../lib/chat-approval-resume";
import {
  claimApprovalDecision,
  getApprovalResponsesForResume,
  shouldSubmitApprovalResumeOnce,
} from "../lib/chat-approval-ui";
import {
  CHAT_TOOL_RISK_CLASSIFICATION,
  getChatToolRiskClass,
} from "../lib/chat-tool-risk";
import {
  beginChatRun,
  ChatSessionRunningError,
  deleteChatSession,
  finishChatRun,
  prepareSessionTransition,
  prepareSessionTransitionWithStore,
  type ApprovalResponse,
} from "../lib/chat-session-store";
import {
  getNoOpUpdateCompletion,
  getSearchDocsCitations,
} from "../lib/chat-response";
import type { ChatDocumentSearch } from "../lib/chat-tools";
import {
  MAX_TOOL_STEPS,
  isRunTokenBudgetExceeded,
} from "../lib/chat-tool-config";

type WeatherLookup = typeof import("../lib/weather").fetchCurrentWeather;

installOrderFixture();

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

async function runMixedDocumentWeatherFlow(input: {
  searchDocuments: ChatDocumentSearch;
  weatherLookup: WeatherLookup;
  finalAnswer: string;
}) {
  const documentQuestion = "What does the document say about closures?";
  const weatherLocation = "Pune";
  const model = new MockLanguageModelV4({
    doStream: [
      toolCallStep("search_docs", "mixed-search-call", {
        query: documentQuestion,
        top_k: 3,
      }),
      toolCallStep("get_weather", "mixed-weather-call", {
        location: weatherLocation,
        units: "metric",
      }),
      textStep(input.finalAnswer),
    ],
  });
  const result = streamText({
    model,
    system: buildMixedDocumentWeatherInstructions(),
    messages: [
      {
        role: "user",
        content:
          "What does the document say about closures, and what's the weather in Pune?",
      },
      {
        role: "user",
        content: buildMixedDocumentWeatherTaskMessage(
          documentQuestion,
          weatherLocation,
        ),
      },
    ],
    tools: createChatTools(
      "00000000-0000-4000-8000-000000000001",
      "mixed-request",
      {
        userId: "user-1",
        searchDocuments: input.searchDocuments,
        weatherLookup: input.weatherLookup,
      },
    ),
    prepareStep: ({ stepNumber }) => {
      const toolChoice =
        getRequiredMixedDocumentWeatherToolChoice(stepNumber);
      return toolChoice ? { toolChoice } : undefined;
    },
    stopWhen: isStepCount(3),
  });

  return {
    answer: await result.text,
    steps: await result.steps,
    model,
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
        orderSnapshot: snapshot(),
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

test("mixed document and weather request executes both tools and gives the model both results", async () => {
  mock.method(console, "info", () => {});
  const searchQueries: string[] = [];
  const weatherLocations: string[] = [];
  const weatherResult = {
    ok: true as const,
    location: "Pune, IN",
    temperature: 31.4,
    temperatureUnit: "C" as const,
    description: "clear sky",
    humidityPercent: 42,
    windSpeed: 2.5,
    windSpeedUnit: "m/s" as const,
  };
  const { answer, steps, model } = await runMixedDocumentWeatherFlow({
    searchDocuments: async (input) => {
      searchQueries.push(input.query);
      return { chunks: [demoChunk] };
    },
    weatherLookup: async ({ location }) => {
      weatherLocations.push(location);
      return weatherResult;
    },
    finalAnswer:
      "The document says closures retain lexical access [chunk-123].\n\nPune is 31.4°C with clear sky.",
  });
  const toolResults = steps.flatMap((step) => step.toolResults);
  const trace = steps.flatMap((step) => [
    ...step.toolCalls.map((call) => `call:${call.toolName}`),
    ...step.toolResults.map((result) => `result:${result.toolName}`),
  ]);
  const citations = getSearchDocsCitations(
    toolResults.map((result) => ({
      toolCallId: result.toolCallId,
      toolName: result.toolName,
      output: result.output,
    })),
    answer,
  );

  assert.deepEqual(searchQueries, [
    "What does the document say about closures?",
  ]);
  assert.deepEqual(weatherLocations, ["Pune"]);
  assert.deepEqual(trace, [
    "call:search_docs",
    "result:search_docs",
    "call:get_weather",
    "result:get_weather",
  ]);
  assert.equal(steps.length, 3);
  assert.match(JSON.stringify(model.doStreamCalls[2]), /lexical environment/);
  assert.match(JSON.stringify(model.doStreamCalls[2]), /clear sky/);
  assert.deepEqual(citations, [{
    id: "chunk-123",
    chunkId: "chunk-123",
    sourceFile: "javascript-basics.pdf",
    pageNumber: 4,
    sectionTitle: "Closures",
  }]);
});

test("a failed weather lookup does not discard successful document search results", async () => {
  mock.method(console, "info", () => {});
  const { answer, steps, model } = await runMixedDocumentWeatherFlow({
    searchDocuments: async () => ({ chunks: [demoChunk] }),
    weatherLookup: async () => ({
      ok: false,
      code: "location-not-found",
      error: "Location not found.",
      retryable: false,
    }),
    finalAnswer:
      "The document says closures retain lexical access [chunk-123]. Weather lookup failed: Location not found.",
  });
  const results = steps.flatMap((step) => step.toolResults);
  const documentResult = results.find(
    (result) => result.toolName === "search_docs",
  );
  const weatherResult = results.find(
    (result) => result.toolName === "get_weather",
  );

  assert.match(answer, /\[chunk-123\]/);
  assert.match(answer, /Location not found/);
  assert.ok(documentResult);
  assert.equal((documentResult?.output as { ok: boolean }).ok, true);
  assert.ok(weatherResult);
  assert.equal((weatherResult?.output as { ok: boolean }).ok, false);
  assert.match(JSON.stringify(model.doStreamCalls[2]), /Location not found/);
});

test("both mixed-request tool failures remain explicit and do not fabricate results", async () => {
  mock.method(console, "info", () => {});
  const { answer, steps, model } = await runMixedDocumentWeatherFlow({
    searchDocuments: async () => {
      throw new Error("Document index unavailable.");
    },
    weatherLookup: async () => ({
      ok: false,
      code: "not-configured",
      error: "Weather lookup is not configured.",
      retryable: false,
    }),
    finalAnswer:
      "I couldn't search the document or retrieve current weather.",
  });
  const results = steps.flatMap((step) => step.toolResults);
  const documentResult = results.find(
    (result) => result.toolName === "search_docs",
  );
  const weatherResult = results.find(
    (result) => result.toolName === "get_weather",
  );

  assert.match(answer, /couldn't search the document/);
  assert.ok(documentResult);
  assert.equal((documentResult?.output as { ok: boolean }).ok, false);
  assert.ok(weatherResult);
  assert.equal((weatherResult?.output as { ok: boolean }).ok, false);
  const finalModelCall = JSON.stringify(model.doStreamCalls[2]);
  assert.match(finalModelCall, /Document search failed/);
  assert.match(finalModelCall, /Weather lookup is not configured/);
});

test("get_record and list_records read only the existing demo fixture", async () => {
  const record = await readRecord("123", fixtureStore);
  assert.equal(record.ok, true);
  if (!record.ok) return;
  assert.equal(record.record.recordId, "123");
  assert.equal(record.record.amount, 5_000);

  const records = await readRecords("delivered", fixtureStore);
  assert.equal(records.ok, true);
  assert.equal(records.count, 1);
  assert.equal(records.records[0].recordId, "123");
});

test("missing records return a structured failure without fabricating data", async () => {
  assert.deepEqual(await readRecord("404", fixtureStore), {
    ok: false,
    error: "Order 404 was not found.",
  });
  assert.equal((await readRecords("cancelled", fixtureStore)).count, 0);
});

test("read-only tools execute automatically while writes and external actions require approval", () => {
  const tools = createChatTools("00000000-0000-4000-8000-000000000001");
  assert.equal(tools.get_record.needsApproval, undefined);
  assert.equal(tools.list_records.needsApproval, undefined);
  assert.equal(typeof tools.update_record.needsApproval, "function");
  assert.equal(tools.refund_order.needsApproval, true);
  assert.equal(getChatToolRiskClass("future_unknown_tool"), "external-action");
  assert.deepEqual(
    Object.keys(CHAT_TOOL_INPUT_SCHEMAS).sort(),
    Object.keys(CHAT_TOOL_RISK_CLASSIFICATION).sort(),
  );
});

test("updateRecord reports identical patches as no-ops and changes real patches", () => {
  const before = getRecord("123");
  assert.equal(before.ok, true);
  if (!before.ok) return;

  try {
    assert.equal(
      isRecordUpdateNoop("123", {
        status: before.record.status,
        opened: before.record.opened,
      }),
      true,
    );
    const noOp = updateRecord("123", {
      status: before.record.status,
      opened: before.record.opened,
    });
    assert.equal(noOp.ok, true);
    if (noOp.ok) {
      assert.equal(noOp.changed, false);
      assert.match(noOp.message, /No update was necessary/);
    }
    assert.deepEqual(getRecord("123"), before);

    const changed = updateRecord("123", {
      opened: !before.record.opened,
    });
    assert.equal(changed.ok, true);
    if (changed.ok) assert.equal(changed.changed, true);
    assert.equal(isRecordUpdateNoop("123", {
      opened: !before.record.opened,
    }), true);
  } finally {
    updateRecord("123", {
      status: before.record.status,
      opened: before.record.opened,
    });
  }
});

test("get_order_details, get_record, list_records, and update_record share the same fixture", async () => {
  const before = getRecord("123");
  assert.equal(before.ok, true);
  if (!before.ok) return;

  try {
    const updated = updateRecord("123", { status: "shipped" });
    assert.equal(updated.ok, true);
    if (!updated.ok) return;
    assert.equal(updated.changed, true);

    const orderDetails = await readOrderDetails("123", fixtureStore);
    const record = await readRecord("123", fixtureStore);
    const listed = await readRecords("shipped", fixtureStore);

    assert.equal(orderDetails.ok, true);
    if (orderDetails.ok) assert.equal(orderDetails.order.status, "shipped");
    assert.equal(record.ok, true);
    if (record.ok) assert.equal(record.record.status, "shipped");
    assert.equal(listed.records.some(({ recordId }) => recordId === "123"), true);
  } finally {
    updateRecord("123", {
      status: before.record.status,
      opened: before.record.opened,
    });
  }
});

test("an explicit supported order update produces the approval tool card", async () => {
  const question =
    "Please update demo order 123 and change its status to shipped.";
  const requiredToolChoice = getRequiredInitialToolChoice(
    question,
    true,
    0,
  );
  assert.deepEqual(requiredToolChoice, {
    type: "tool",
    toolName: "update_record",
  });
  assert.equal(getRequiredInitialToolChoice(question, true, 1), undefined);
  assert.equal(
    getRequiredInitialToolChoice("How do I update order 123 to shipped?", true, 0),
    undefined,
  );

  const model = new MockLanguageModelV4({
    doStream: [
      toolCallStep("update_record", "update-call", {
        record_id: "123",
        patch: { status: "shipped" },
      }),
    ],
  });
  const result = streamText({
    model,
    messages: [{ role: "user", content: question }],
    tools: createChatTools("00000000-0000-4000-8000-000000000001"),
    prepareStep: ({ stepNumber }) => {
      const toolChoice = getRequiredInitialToolChoice(
        question,
        true,
        stepNumber,
      );
      return toolChoice ? { toolChoice } : undefined;
    },
  });
  const approvalRequest = (await result.content).find(
    (part) => part.type === "tool-approval-request",
  );
  const steps = await result.steps;

  assert.ok(approvalRequest);
  assert.ok(
    steps.some((step) =>
      step.content.some((part) => part.type === "tool-approval-request"),
    ),
  );
  if (approvalRequest?.type === "tool-approval-request") {
    assert.equal(approvalRequest.toolCall.toolName, "update_record");
  }
  const record = getRecord("123");
  assert.equal(record.ok, true);
  if (record.ok) assert.equal(record.record.status, "delivered");
});

test("a missing order update returns not-found without creating an approval request", async () => {
  const question = "Update demo order 999 to shipped.";
  const model = new MockLanguageModelV4({
    doStream: [
      toolCallStep("update_record", "missing-order-call", {
        record_id: "999",
        patch: { status: "shipped" },
      }),
      textStep("The requested demo order was not found."),
    ],
  });
  const result = streamText({
    model,
    messages: [{ role: "user", content: question }],
    tools: createChatTools("00000000-0000-4000-8000-000000000001"),
    prepareStep: ({ stepNumber }) => {
      const toolChoice = getRequiredInitialToolChoice(
        question,
        true,
        stepNumber,
      );
      return toolChoice ? { toolChoice } : undefined;
    },
    stopWhen: isStepCount(2),
  });

  const answer = await result.text;
  const steps = await result.steps;
  const toolResult = steps.flatMap((step) => step.toolResults)[0];
  const content = steps.flatMap((step) => step.content);

  assert.equal(answer, "The requested demo order was not found.");
  assert.equal(toolResult?.toolName, "update_record");
  assert.deepEqual(toolResult?.output, {
    ok: false,
    error: "Record 999 was not found.",
    retryable: false,
    code: "tool-error",
  });
  assert.equal(
    content.some((part) => part.type === "tool-approval-request"),
    false,
  );
  assert.equal(getRecord("999").ok, false);
});

test("an update to the current order status skips approval and persists a clear response", async () => {
  const before = getRecord("123");
  assert.equal(before.ok, true);
  if (!before.ok) return;

  const updated = updateRecord("123", { status: "shipped" });
  assert.equal(updated.ok, true);
  if (!updated.ok) return;

  const question =
    "Please update demo order 123 and change its status to shipped.";
  const model = new MockLanguageModelV4({
    doStream: [
      toolCallStep("update_record", "noop-update-call", {
        record_id: "123",
        patch: { status: "shipped" },
      }),
      textStep("Order 123 is already shipped. No update was necessary."),
    ],
  });
  const result = streamText({
    model,
    messages: [{ role: "user", content: question }],
    tools: createChatTools("00000000-0000-4000-8000-000000000001"),
    prepareStep: ({ stepNumber }) => {
      const toolChoice = getRequiredInitialToolChoice(
        question,
        true,
        stepNumber,
      );
      return toolChoice ? { toolChoice } : undefined;
    },
    stopWhen: isStepCount(2),
  });

  try {
    const answer = await result.text;
    const steps = await result.steps;
    const content = steps.flatMap((step) => step.content);
    const toolResult = steps.flatMap((step) => step.toolResults)[0];

    assert.equal(
      answer,
      "Order 123 is already shipped. No update was necessary.",
    );
    assert.equal(
      content.some((part) => part.type === "tool-approval-request"),
      false,
    );
    assert.equal(toolResult?.toolName, "update_record");
    assert.equal(
      (toolResult?.output as { changed: boolean }).changed,
      false,
    );
    assert.match(
      (toolResult?.output as { message: string }).message,
      /Order 123 is already shipped/,
    );
    const noOpResult = [{
      toolCallId: toolResult?.toolCallId ?? "noop-update-call",
      toolName: "update_record",
      output: toolResult?.output,
    }];
    assert.deepEqual(getNoOpUpdateCompletion({
      results: noOpResult,
      modelText: "",
      finishReason: "stop",
    }), {
      answer: "Order 123 is already shipped. No update was necessary.",
      text: "Order 123 is already shipped. No update was necessary.",
    });
    assert.deepEqual(getNoOpUpdateCompletion({
      results: noOpResult,
      modelText: "I checked order 123.",
      finishReason: "tool-calls",
    }), {
      answer: "Order 123 is already shipped. No update was necessary.",
      text: "I checked order 123.\n\nOrder 123 is already shipped. No update was necessary.",
    });

    const toolPart: UIMessage["parts"][number] = {
      type: "tool-update_record",
      toolCallId: "noop-update-call",
      state: "output-available",
      input: { record_id: "123", patch: { status: "shipped" } },
      output: toolResult?.output,
    };
    const messages: UIMessage[] = [
      {
        id: "noop-user",
        role: "user",
        parts: [{ type: "text", text: question }],
      },
      {
        id: "noop-assistant",
        role: "assistant",
        parts: [toolPart, { type: "text", text: answer }],
      },
    ];
    let persistedParameters: unknown[] | undefined;
    mock.method(
      getDatabasePool(),
      "query",
      async (_query: string, parameters?: unknown[]) => {
        persistedParameters = parameters;
        return { rows: [], rowCount: 1 } as never;
      },
    );
    await finishChatRun({
      chatId: "00000000-0000-4000-8000-000000000001",
      userId: "user-1",
      runMessageId: "noop-user",
      messages,
      stepCount: 2,
      runTokenCount: 120,
    });

    assert.equal(persistedParameters?.[5], "ready");
    assert.deepEqual(JSON.parse(String(persistedParameters?.[2])), []);
    assert.match(String(persistedParameters?.[1]), /No update was necessary/);
    assert.equal(getRecord("123").ok, true);
    const record = getRecord("123");
    if (record.ok) assert.equal(record.record.status, "shipped");
  } finally {
    updateRecord("123", {
      status: before.record.status,
      opened: before.record.opened,
    });
  }
});

test("a stale no-op approval cannot resume when a normal message follows", async () => {
  const before = getRecord("123");
  assert.equal(before.ok, true);
  if (!before.ok) return;

  try {
    updateRecord("123", { status: "shipped" });
    const session = pendingUpdateSession();
    session.status = "awaiting_approval";

    const normalMessage: UIMessage = {
      id: "normal-follow-up",
      role: "user",
      parts: [{ type: "text", text: "What is the order status?" }],
    };
    const transition = await prepareSessionTransitionWithStore(
      session,
      { type: "message", message: normalMessage },
      validateChatToolInput,
    );

    assert.equal(transition.messages.at(-1)?.id, "normal-follow-up");
    const lastAssistant = [...transition.messages]
      .reverse()
      .find((message) => message.role === "assistant");
    assert.ok(lastAssistant);
    assert.deepEqual(
      getApprovalResponsesForResume([lastAssistant]),
      [],
    );
    const stalePart = transition.messages[0]?.parts[0];
    if (stalePart && stalePart.type === "tool-update_record") {
      assert.notEqual(stalePart.state, "approval-requested");
      assert.notEqual(stalePart.state, "approval-responded");
    }
  } finally {
    updateRecord("123", {
      status: before.record.status,
      opened: before.record.opened,
    });
  }
});

test("a stale approval for a missing record cannot block a new request", async () => {
  const session = pendingUpdateSession();
  const missingInput = {
    record_id: "999",
    patch: { status: "shipped" as const },
  };
  const pendingMessage = session.messages[0];
  assert.ok(pendingMessage);
  const pendingPart = pendingMessage.parts[0];
  assert.ok(pendingPart && pendingPart.type === "tool-update_record");

  session.messages[0] = {
    ...pendingMessage,
    parts: [{ ...pendingPart, input: missingInput }],
  };
  session.pendingToolCalls[0] = {
    ...session.pendingToolCalls[0],
    input: missingInput,
  };

  const normalMessage: UIMessage = {
    id: "new-request-after-missing-order",
    role: "user",
    parts: [{ type: "text", text: "What orders are available?" }],
  };
  const transition = await prepareSessionTransitionWithStore(
    session,
    { type: "message", message: normalMessage },
    validateChatToolInput,
  );
  const sanitizedPart = transition.messages[0]?.parts[0];

  assert.equal(transition.messages.at(-1)?.id, normalMessage.id);
  assert.ok(sanitizedPart && sanitizedPart.type === "tool-update_record");
  assert.equal(sanitizedPart.state, "output-available");
  assert.deepEqual(sanitizedPart.output, {
    ok: false,
    error: "Record 999 was not found.",
  });
  assert.deepEqual(getApprovalResponsesForResume([transition.messages[0]]), []);
  assert.equal(getRecord("999").ok, false);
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

test("rejected approval resolves to a persisted denial and non-empty assistant response", async () => {
  const transition = prepareSessionTransition(
    pendingUpdateSession(),
    { type: "approval", approvalResponses: approval(false) },
    validateChatToolInput,
  );
  const result = await resolveApprovalResume({
    messages: transition.messages,
    tools: createChatTools("00000000-0000-4000-8000-000000000001"),
    modelMessages: [{ role: "user", content: "Update demo order 123." }],
    requestId: "request-approval-rejected",
    chatId: "00000000-0000-4000-8000-000000000001",
  });

  const resolvedPart = result.messages[0].parts[0];
  assert.equal(resolvedPart.type, "tool-update_record");
  if (resolvedPart.type !== "tool-update_record") return;
  assert.equal(resolvedPart.state, "output-denied");
  assert.equal(resolvedPart.approval.approved, false);
  assert.match(result.answer, /rejected/);
  assert.match(result.answer, /not performed/);
  assert.ok(result.answer.trim().length > 0);

  const record = getRecord("123");
  assert.equal(record.ok, true);
  if (record.ok) assert.equal(record.record.status, "delivered");

  const finalMessages: UIMessage[] = [
    ...result.messages,
    {
      id: "approval-rejected-final",
      role: "assistant",
      parts: [{ type: "text", text: result.answer }],
    },
  ];
  let persistedParameters: unknown[] | undefined;
  mock.method(
    getDatabasePool(),
    "query",
    async (_query: string, parameters?: unknown[]) => {
    persistedParameters = parameters;
    return { rows: [], rowCount: 1 } as never;
    },
  );
  await finishChatRun({
    chatId: "00000000-0000-4000-8000-000000000001",
    userId: "user-1",
    runMessageId: "test-run",
    messages: finalMessages,
    stepCount: 2,
    runTokenCount: 120,
  });

  assert.equal(persistedParameters?.[5], "ready");
  const persistedMessages = JSON.parse(String(persistedParameters?.[1])) as UIMessage[];
  assert.equal(persistedMessages[0].parts[0].type, "tool-update_record");
  assert.equal(
    (persistedMessages[0].parts[0] as { state: string }).state,
    "output-denied",
  );
  assert.match(
    JSON.stringify(persistedMessages.at(-1)?.parts),
    /rejected/,
  );
});

test("approved update executes once and confirms the actual tool result", async () => {
  const transition = prepareSessionTransition(
    pendingUpdateSession(),
    { type: "approval", approvalResponses: approval(true) },
    validateChatToolInput,
  );
  const originalTools = createChatTools(
    "00000000-0000-4000-8000-000000000001",
    undefined,
    {
      approvedOrderUpdates: new Map([["update-call", {
        approvalId: "update-approval",
        snapshot: transition.pendingToolCalls![0].orderSnapshot!,
      }]]),
      approvalTransaction: {} as PoolClient,
    },
  );
  const originalExecute = originalTools.update_record.execute;
  assert.ok(originalExecute);
  let executionCount = 0;
  const tools: typeof originalTools = {
    ...originalTools,
    update_record: {
      ...originalTools.update_record,
      execute: (input, options) => {
        executionCount += 1;
        return originalExecute(input, options);
      },
    },
  };

  const before = getRecord("123");
  assert.equal(before.ok, true);
  if (!before.ok) return;

  try {
    const result = await resolveApprovalResume({
      messages: transition.messages,
      tools,
      modelMessages: [{ role: "user", content: "Update demo order 123." }],
      requestId: "request-approval-approved",
      chatId: "00000000-0000-4000-8000-000000000001",
    });

    assert.equal(executionCount, 1);
    const record = getRecord("123");
    assert.equal(record.ok, true);
    if (record.ok) assert.equal(record.record.status, "shipped");
    assert.match(result.answer, /Order 123 now has status shipped/);

    const resolvedPart = result.messages[0].parts[0];
    assert.equal(resolvedPart.type, "tool-update_record");
    if (resolvedPart.type === "tool-update_record") {
      assert.equal(resolvedPart.state, "output-available");
      assert.deepEqual(
        (resolvedPart.output as { record: { status: string } }).record.status,
        "shipped",
      );
    }
  } finally {
    if (before.ok) {
      updateRecord("123", {
        status: before.record.status,
        opened: before.record.opened,
      });
    }
  }
});

test("an approved tool exception is surfaced without leaking its raw error", async () => {
  const transition = prepareSessionTransition(
    pendingUpdateSession(),
    { type: "approval", approvalResponses: approval(true) },
    validateChatToolInput,
  );
  const originalTools = createChatTools(
    "00000000-0000-4000-8000-000000000001",
  );
  const tools: typeof originalTools = {
    ...originalTools,
    update_record: {
      ...originalTools.update_record,
      execute: () => {
        throw new Error("internal database stack detail");
      },
    },
  };

  const result = await resolveApprovalResume({
    messages: transition.messages,
    tools,
    modelMessages: [{ role: "user", content: "Update demo order 123." }],
    requestId: "request-approval-failure",
    chatId: "00000000-0000-4000-8000-000000000001",
  });

  assert.equal(result.calls[0].outcome, "error");
  assert.match(result.answer, /could not be completed/);
  assert.doesNotMatch(result.answer, /internal database stack detail/);
  const resolvedPart = result.messages[0].parts[0];
  assert.equal(resolvedPart.type, "tool-update_record");
  if (resolvedPart.type === "tool-update_record") {
    assert.equal(resolvedPart.state, "output-error");
    assert.doesNotMatch(resolvedPart.errorText, /internal database stack detail/);
  }
});

test("approval transport derives decisions from message state and submits once", () => {
  const approvalMessage: UIMessage[] = [{
    id: "assistant-approval",
    role: "assistant",
    parts: [{
      type: "tool-update_record",
      toolCallId: "update-call",
      state: "approval-responded",
      input: { record_id: "123", patch: { status: "shipped" } },
      approval: {
        id: "update-approval",
        approved: false,
        reason: "User declined.",
      },
    }],
  }];
  const approvalResponses = getApprovalResponsesForResume(approvalMessage);
  assert.deepEqual(approvalResponses, [{
    id: "update-approval",
    approved: false,
    reason: "User declined.",
    input: { record_id: "123", patch: { status: "shipped" } },
  }]);

  const submittedIds = new Set<string>();
  assert.equal(claimApprovalDecision(submittedIds, "update-approval"), true);
  assert.equal(claimApprovalDecision(submittedIds, "update-approval"), false);
  assert.deepEqual(
    getApprovalResponsesForResume(approvalMessage, submittedIds),
    [],
  );

  const gate = { armed: true };
  assert.equal(shouldSubmitApprovalResumeOnce(gate, approvalMessage), true);
  assert.equal(shouldSubmitApprovalResumeOnce(gate, approvalMessage), false);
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

test("a replayed approval resume is rejected by the locked session transition", async () => {
  const session = pendingUpdateSession();
  const chatId = "00000000-0000-4000-8000-000000000001";
  let storedRow = {
    chat_id: chatId,
    messages: session.messages,
    pending_tool_calls: session.pendingToolCalls,
    step_count: session.stepCount,
    run_token_count: session.runTokenCount,
    status: session.status,
    user_id: "user-1",
  };
  const fakeClient = {
    async query(sql: string, parameters?: unknown[]) {
      if (sql.includes("SELECT chat_id")) {
        return { rows: [storedRow], rowCount: 1 };
      }
      if (sql.includes("UPDATE chat_agent_sessions")) {
        storedRow = {
          ...storedRow,
          messages: JSON.parse(String(parameters?.[1])) as UIMessage[],
          pending_tool_calls: [],
          step_count: Number(parameters?.[2]),
          run_token_count: Number(parameters?.[3]),
          status: "running",
        };
        return { rows: [], rowCount: 1 };
      }
      return { rows: [], rowCount: 1 };
    },
    release() {},
  };
  mock.method(getDatabasePool(), "connect", async () => fakeClient as never);

  const tools = createChatTools(chatId);
  const originalRecord = getRecord("123");
  assert.equal(originalRecord.ok, true);
  if (!originalRecord.ok) return;

  try {
    const firstResume = await beginChatRun(
      chatId,
      "user-1",
      { type: "approval", approvalResponses: approval(true) },
      validateChatToolInput,
      (transition) => transition,
    );
    const result = await resolveApprovalResume({
      messages: firstResume.messages,
      tools,
      modelMessages: [{ role: "user", content: "Update demo order 123." }],
      requestId: "request-approval-replay",
      chatId,
    });

    assert.equal(result.calls.length, 1);
    assert.equal(result.calls[0].outcome, "available");
    await assert.rejects(
      beginChatRun(
        chatId,
        "user-1",
        { type: "approval", approvalResponses: approval(true) },
        validateChatToolInput,
        (transition) => transition,
      ),
      /not waiting for tool approval/,
    );
    assert.equal(storedRow.status, "running");
  } finally {
    updateRecord("123", {
      status: originalRecord.record.status,
      opened: originalRecord.record.opened,
    });
  }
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
