import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import test, { mock } from "node:test";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import type { LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { agentTasks } from "../eval/agent-tasks";
import { runChatRoute } from "../eval/agent-route-harness";
import {
  MAX_RUN_TOKENS,
  MAX_TOOL_REPAIR_ATTEMPTS,
  MAX_TOOL_STEPS,
  STALE_CHAT_RUN_MS,
} from "../lib/chat-tool-config";
import { getChatTestOverrides, withChatTestOverrides } from "../lib/chat-test-context";
import {
  ProviderRateLimitError,
  PROVIDER_RATE_LIMIT_MESSAGE,
} from "../lib/llm";

type Event = {
  event: string;
  tool?: string;
  input?: unknown;
  output?: unknown;
};
type Result = {
  id: string;
  status: "PASS" | "FAIL" | "BLOCKED";
  trace: Event[];
};

function answerStep(text: string) {
  return {
    stream: simulateReadableStream({ chunks: [
      { type: "stream-start" as const, warnings: [] },
      { type: "text-start" as const, id: "answer" },
      { type: "text-delta" as const, id: "answer", delta: text },
      { type: "text-end" as const, id: "answer" },
      { type: "finish" as const, usage: {
        inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 },
        outputTokens: { total: 5, text: 5, reasoning: 0 },
      }, finishReason: { unified: "stop" as const, raw: "stop" } },
    ] }),
  };
}

function toolCallStep(
  toolName: string,
  toolCallId: string,
  input: unknown,
  inputTokens = 10,
) {
  return {
    stream: simulateReadableStream({ chunks: [
      { type: "stream-start" as const, warnings: [] },
      {
        type: "tool-call" as const,
        toolCallId,
        toolName,
        input: JSON.stringify(input),
      },
      { type: "finish" as const, usage: {
        inputTokens: {
          total: inputTokens,
          noCache: inputTokens,
          cacheRead: 0,
          cacheWrite: 0,
        },
        outputTokens: { total: 5, text: 5, reasoning: 0 },
      }, finishReason: { unified: "tool-calls" as const, raw: "tool_calls" } },
    ] }),
  };
}

function stalledAnswerModel() {
  return new MockLanguageModelV4({
    doStream: async ({ abortSignal }) => ({
      stream: new ReadableStream<LanguageModelV4StreamPart>({
        start(controller) {
          controller.enqueue({ type: "stream-start", warnings: [] });
          controller.enqueue({ type: "text-start", id: "partial" });
          controller.enqueue({
            type: "text-delta",
            id: "partial",
            delta: "Partial answer.",
          });
          const errorAfterAbort = () => {
            controller.error(abortSignal?.reason);
          };
          if (abortSignal?.aborted) {
            errorAfterAbort();
          } else {
            abortSignal?.addEventListener("abort", errorAfterAbort, {
              once: true,
            });
          }
        },
      }),
    }),
  });
}

async function inTestEnvironment<T>(run: () => Promise<T>) {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
    return await run();
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
}

const closureChunk = {
  chunk_id: "closure",
  document_id: "document",
  source_file: "js-intro.pdf",
  page_number: 17,
  section_title: null,
  content: "The closure prints world.",
  token_count: 5,
  similarity: 0.9,
  hybrid_score: 0.03,
  vector_rank: 1,
  keyword_rank: 1,
};

test("a citation following punctuation does not trigger a retry", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
    const model = new MockLanguageModelV4({
      doStream: [answerStep("The closure prints world.\u202f[1]")],
    });
    const result = await runChatRoute({
      question: "What does the document say about closures?",
      model,
      chunks: [closureChunk],
    });
    assert.equal(model.doStreamCalls.length, 1);
    assert.equal(result.logs.some((entry) => entry.event === "chat.rag.answer.citation_retry"), false);
    const citations = result.events.find((event) => event.type === "data-document-citations")?.data;
    assert.ok(Array.isArray(citations));
    assert.equal(citations[0].pageNumber, 17);
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("a failed citation retry does not verify an answer with an uncited claim", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
    const model = new MockLanguageModelV4({
      doStream: [
        answerStep("The closure prints world [1]. An unsupported claim."),
        answerStep("The closure prints world without a citation."),
      ],
    });
    const result = await runChatRoute({
      question: "What does the document say about closures?",
      model,
      chunks: [closureChunk],
    });
    assert.equal(model.doStreamCalls.length, 2);
    assert.ok(result.logs.some((entry) => entry.event === "chat.rag.answer.citation_retry_failed"));
    assert.ok(result.logs.some((entry) =>
      entry.event === "chat.rag.answer.citation_retry" &&
      entry.reason === "document-answer-had-uncited-statements"));
    assert.equal(result.events.some((event) => event.type === "data-document-citations"), false);
    const source = result.events.find((event) => event.type === "data-answer-source")?.data;
    assert.ok(source && typeof source === "object" && "mode" in source);
    assert.equal(source.mode, "unverified");
    const answer = result.events.filter((event) => event.type === "text-delta").map((event) => event.delta).join("");
    assert.ok(answer.startsWith("The closure prints world [1]. An unsupported claim."));
    assert.match(answer, /citation verification failed/i);
    assert.match(answer, /may not be fully supported by the document/i);
    assert.doesNotMatch(answer, /service is busy/i);
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("a successful citation retry returns the verified answer", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
    const model = new MockLanguageModelV4({
      doStream: [
        answerStep("The closure prints world [1]. An unsupported claim."),
        answerStep("The closure prints world [1]."),
      ],
    });
    const result = await runChatRoute({
      question: "What does the document say about closures?",
      model,
      chunks: [closureChunk],
    });
    assert.equal(model.doStreamCalls.length, 2);
    assert.equal(result.logs.some((entry) => entry.event === "chat.rag.answer.citation_retry_failed"), false);
    const answer = result.events.filter((event) => event.type === "text-delta").map((event) => event.delta).join("");
    assert.equal(answer, "The closure prints world [1].");
    const citations = result.events.find((event) => event.type === "data-document-citations")?.data;
    assert.ok(Array.isArray(citations));
    assert.equal(citations[0].pageNumber, 17);
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("chat test overrides are test-only and isolated across concurrent calls", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  try {
    env.NODE_ENV = "production";
    assert.throws(() => withChatTestOverrides({}, () => {}), /only available in the test environment/);
    assert.equal(getChatTestOverrides(), undefined);
    env.NODE_ENV = "test";
    const first = {};
    const second = {};
    await Promise.all([
      withChatTestOverrides(first, async () => {
        await new Promise((resolve) => setTimeout(resolve, 5));
        assert.equal(getChatTestOverrides(), first);
      }),
      withChatTestOverrides(second, async () => {
        await Promise.resolve();
        assert.equal(getChatTestOverrides(), second);
      }),
    ]);
    assert.equal(getChatTestOverrides(), undefined);
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("document tool preserves five large chunks and cites the actual fifth result", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
    const chunks = Array.from({ length: 5 }, (_, index) => ({
      chunk_id: `chunk-${index + 1}`,
      document_id: "document",
      source_file: "javascript.pdf",
      page_number: index + 1,
      section_title: "Closures",
      content: index === 4 ? "The closure prints world." : "context ".repeat(700),
      token_count: 700,
      similarity: 0.9,
      hybrid_score: 0.05 - index * 0.001,
      vector_rank: index + 1,
      keyword_rank: index + 1,
    }));
    const model = new MockLanguageModelV4({
      doStream: [{
        stream: simulateReadableStream({ chunks: [
          { type: "stream-start", warnings: [] },
          { type: "text-start", id: "answer" },
          { type: "text-delta", id: "answer", delta: "The closure prints world [5]." },
          { type: "text-end", id: "answer" },
          { type: "finish", usage: {
            inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 },
            outputTokens: { total: 5, text: 5, reasoning: 0 },
          }, finishReason: { unified: "stop", raw: "stop" } },
        ] }),
      }],
    });
    const result = await runChatRoute({
      question: "What does the document say about closures?",
      model,
      chunks,
    });
    assert.equal(result.retrievals[0].topK, 5);
    const output = result.documentToolResults[0].output;
    assert.ok(output && typeof output === "object" && "results" in output);
    assert.ok(Array.isArray(output.results));
    assert.equal(output.results.length, 5);
    assert.equal(output.results[4].content, chunks[4].content);
    assert.match(JSON.stringify(model.doStreamCalls.at(-1)), /The closure prints world/);
    const citations = result.events.find((event) => event.type === "data-document-citations")?.data;
    assert.ok(Array.isArray(citations));
    assert.deepEqual(citations.map(({ id, chunkId, pageNumber }) => [id, chunkId, pageNumber]), [[5, "chunk-5", 5]]);
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("document tool failure returns a service error without generating an answer", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
    const model = new MockLanguageModelV4({
      doStream: async () => { throw new Error("The answer model must not be called."); },
    });
    const result = await runChatRoute({
      question: "What does the document say about closures?",
      model,
      retrievalError: new Error("private retrieval error"),
      expectedStatus: 503,
    });
    assert.match(result.body, /Unable to retrieve your documents/);
    assert.doesNotMatch(result.body, /private retrieval error/);
    assert.equal(model.doStreamCalls.length, 0);
    assert.ok(result.logs.some((entry) => entry.event === "agent.tool.failed" && entry.toolName === "search_docs"));
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("the chat route streams a safe rate-limit response after provider failure", async () => {
  const providerError = new ProviderRateLimitError(60_000, 1_000);
  const model = new MockLanguageModelV4({
    doStream: async () => {
      throw providerError;
    },
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      model,
      generalMode: true,
    }),
  );

  assert.equal(model.doStreamCalls.length, 1);
  assert.ok(result.body.includes(PROVIDER_RATE_LIMIT_MESSAGE));
  assert.ok(result.logs.some((entry) =>
    entry.event === "chat.generation.error" &&
    entry.providerErrorCategory === "rate-limit"));
  assert.doesNotMatch(result.body, /remainingRequestBudgetMs|60_000/);
});

test("a valid chat ID with no existing session starts a new signed-in chat", async () => {
  const model = new MockLanguageModelV4({
    doStream: async () => answerStep("A mocked answer."),
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      model,
      generalMode: true,
    }),
  );
  assert.match(result.body, /A mocked answer\./);
  assert.equal(result.row?.user_id, "evaluation-user");
  assert.equal(result.row?.status, "ready");
  assert.ok(result.row?.messages.some((message) => message.id === "evaluation-message"));
  assert.equal(model.doStreamCalls.length, 1);
});

test("signed-in general fallback answers after document retrieval finds no match", async () => {
  const model = new MockLanguageModelV4({
    doStream: async () => answerStep("A general answer."),
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({ question: "Hello again", model, generalMode: true }),
  );
  assert.equal(result.retrievals.length, 1);
  assert.equal(model.doStreamCalls.length, 1);
  assert.match(result.body, /A general answer\./);
});

function provider500() {
  return Object.assign(new Error("private provider failure"), { statusCode: 500 });
}

function partialAnswerThen500(text: string) {
  return {
    stream: simulateReadableStream({ chunks: [
      { type: "stream-start" as const, warnings: [] },
      { type: "text-start" as const, id: "partial" },
      { type: "text-delta" as const, id: "partial", delta: text },
      { type: "error" as const, error: provider500() },
    ] }),
  };
}

function assertClosedStream(result: Awaited<ReturnType<typeof runChatRoute>>) {
  assert.match(result.body, /data: \[DONE\]\s*$/);
  assert.ok(result.events.some((event) =>
    event.type === "data-token-audit" &&
    event.data !== null && typeof event.data === "object" &&
    "status" in event.data && event.data.status === "failed"));
  assert.ok(result.logs.some((entry) =>
    entry.event === "chat.generation.error" &&
    entry.providerErrorStatusCode === 500));
  assert.ok(result.row);
  assert.equal(result.row.status, "ready");
}

test("the chat route closes cleanly when the first model call returns 500", { timeout: 5_000 }, async () => {
  const model = new MockLanguageModelV4({
    doStream: async () => { throw provider500(); },
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({ question: "What is 2 + 2?", model, generalMode: true }),
  );

  assert.equal(model.doStreamCalls.length, 1);
  assertClosedStream(result);
  assert.match(result.body, /unexpected error/i);
  assert.doesNotMatch(result.body, /private provider failure/);
  assert.ok(result.events.some((event) => event.type === "error"));
  assert.deepEqual(
    result.events.filter((event) => event.type === "text-delta").map((event) => event.delta),
    ["The assistant encountered an unexpected error. Please try again."],
  );
  const savedText = result.row?.messages
    .filter((message) => message.role === "assistant")
    .flatMap((message) => message.parts)
    .filter((part) => part.type === "text")
    .map((part) => part.text);
  assert.deepEqual(savedText, []);
});

test("the chat route preserves a successful tool result after a continuation 500", { timeout: 5_000 }, async () => {
  let calls = 0;
  const model = new MockLanguageModelV4({
    doStream: async () => {
      if (++calls === 1) {
        return toolCallStep("calculator", "calculator-500", { expression: "2 + 2" });
      }
      return partialAnswerThen500("Partial tool answer.");
    },
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({ question: "What is 2 + 2?", model, generalMode: true }),
  );

  assert.equal(model.doStreamCalls.length, 2);
  assertClosedStream(result);
  assert.match(result.body, /model could not finish/i);
  assert.match(result.body, /calculator/);
  assert.match(result.body, /4/);
  assert.ok(result.row?.messages.some((message) =>
    message.role === "assistant" &&
    message.parts.some((part) =>
      part.type === "tool-calculator" && part.state === "output-available" &&
      JSON.stringify(part.output).includes("4"))));
  assert.ok(result.row?.messages.some((message) =>
    message.role === "assistant" && message.parts.some((part) =>
      part.type === "text" && part.text.includes("Partial tool answer."))));
  assert.ok(result.events.some((event) => event.type === "tool-output-available"));
  assert.ok(result.events.some((event) =>
    event.type === "text-delta" && event.delta === "Partial tool answer."));
});

test("the chat route persists text streamed before a provider 500", { timeout: 5_000 }, async () => {
  const model = new MockLanguageModelV4({
    doStream: async () => partialAnswerThen500("A partial answer."),
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({ question: "What is 2 + 2?", model, generalMode: true }),
  );

  assert.equal(model.doStreamCalls.length, 1);
  assertClosedStream(result);
  assert.match(result.body, /unexpected error/i);
  assert.ok(result.events.some((event) =>
    event.type === "text-delta" && event.delta === "A partial answer."));
  assert.ok(result.row?.messages.some((message) =>
    message.role === "assistant" &&
    message.parts.some((part) =>
      part.type === "text" && part.text.includes("A partial answer."))));
});

test("the chat route retries a transient provider 500 before streaming", { timeout: 5_000 }, async () => {
  const env = process.env;
  const originalGroqKey = env.GROQ_API_KEY;
  const originalOpenAiKey = env.OPENAI_API_KEY;
  const originalFaultMode = env.LLM_FAULT_MODE;
  env.GROQ_API_KEY = "test-key-not-sent";
  delete env.OPENAI_API_KEY;
  delete env.LLM_FAULT_MODE;
  let requests = 0;
  mock.method(globalThis, "fetch", async (input: string | URL | Request) => {
    assert.match(String(input), /^https:\/\/api\.groq\.com\/openai\/v1\/chat\/completions$/);
    requests += 1;
    if (requests === 1) {
      return Response.json(
        { error: { message: "temporary provider error", type: "server_error" } },
        { status: 500, headers: { "retry-after-ms": "0" } },
      );
    }
    assert.equal(requests, 2);
    const chunks = [
      { choices: [{ index: 0, delta: { content: "The answer is 4." }, finish_reason: null }] },
      { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
    ];
    return new Response(
      `${chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join("")}data: [DONE]\n\n`,
      { headers: { "content-type": "text/event-stream" } },
    );
  });
  try {
    const result = await inTestEnvironment(() =>
      runChatRoute({ question: "What is 2 + 2?", generalMode: true }),
    );

    assert.equal(requests, 2);
    assert.match(result.body, /data: \[DONE\]\s*$/);
    assert.ok(result.events.some((event) =>
      event.type === "text-delta" && event.delta === "The answer is 4."));
    assert.ok(result.events.some((event) =>
      event.type === "data-token-audit" &&
      event.data !== null && typeof event.data === "object" &&
      "status" in event.data && event.data.status === "completed"));
    assert.ok(result.logs.some((entry) =>
      entry.event === "llm.provider.retry" &&
      entry.providerErrorStatusCode === 500));
    assert.equal(result.row?.status, "ready");
    assert.ok(result.row?.messages.some((message) =>
      message.role === "assistant" &&
      message.parts.some((part) =>
        part.type === "text" && part.text.includes("The answer is 4."))));
  } finally {
    mock.restoreAll();
    if (originalGroqKey === undefined) delete env.GROQ_API_KEY;
    else env.GROQ_API_KEY = originalGroqKey;
    if (originalOpenAiKey === undefined) delete env.OPENAI_API_KEY;
    else env.OPENAI_API_KEY = originalOpenAiKey;
    if (originalFaultMode === undefined) delete env.LLM_FAULT_MODE;
    else env.LLM_FAULT_MODE = originalFaultMode;
  }
});

function databaseUnavailable() {
  return Object.assign(new Error("private database failure"), { code: "ECONNRESET" });
}

test("the chat route fails before generation when saving the user message fails", { timeout: 5_000 }, async () => {
  const model = new MockLanguageModelV4({ doStream: async () => answerStep("Never generated.") });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      model,
      generalMode: true,
      expectedStatus: 500,
      databaseFailure: ({ phase }) => phase === "begin" ? databaseUnavailable() : undefined,
    }),
  );

  assert.match(result.body, /unable to start the chat session/i);
  assert.doesNotMatch(result.body, /private database failure/);
  assert.equal(model.doStreamCalls.length, 0);
  assert.equal(result.row, undefined);
  assert.ok(result.logs.some((entry) =>
    entry.event === "chat.session.persistence.error" && entry.operation === "begin"));
});

test("a failed final checkpoint does not hide an already streamed answer", { timeout: 5_000 }, async () => {
  const model = new MockLanguageModelV4({ doStream: async () => answerStep("The answer is 4.") });
  let answerWriteAttempted = false;
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      model,
      generalMode: true,
      databaseFailure: ({ phase, messages }) => {
        if (phase !== "checkpoint") return;
        answerWriteAttempted = messages.some((message) =>
          message.role === "assistant" && message.parts.some((part) =>
            part.type === "text" && part.text === "The answer is 4."));
        return databaseUnavailable();
      },
    }),
  );

  assert.match(result.body, /The answer is 4\./);
  assert.match(result.body, /data: \[DONE\]\s*$/);
  assert.ok(result.events.some((event) =>
    event.type === "error" &&
    event.errorText === "The response could not be confirmed as saved. Check your chat history before continuing."));
  assert.doesNotMatch(result.body, /private database failure/);
  assert.equal(model.doStreamCalls.length, 1);
  assert.equal(answerWriteAttempted, true);
  assert.equal(result.row?.status, "ready");
  assert.ok(result.logs.some((entry) =>
    entry.event === "chat.session.persistence.error" && entry.operation === "checkpoint"));
});

test("a second message succeeds after a failed final checkpoint", { timeout: 5_000 }, async () => {
  let calls = 0;
  let failedCheckpoint = false;
  const model = new MockLanguageModelV4({
    doStream: async () => answerStep(++calls === 1 ? "First answer." : "Follow-up answer."),
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      followUpQuestion: "What is 3 + 3?",
      model,
      generalMode: true,
      databaseFailure: ({ phase }) => {
        if (phase === "checkpoint" && !failedCheckpoint) {
          failedCheckpoint = true;
          return databaseUnavailable();
        }
      },
    }),
  );

  assert.match(result.body, /First answer\./);
  assert.match(result.body, /response could not be confirmed as saved/i);
  assert.equal(result.row?.status, "ready");
  assert.match(result.followUp?.body ?? "", /Follow-up answer\./);
  assert.equal(result.followUp?.row?.status, "ready");
  assert.ok(result.followUp?.row?.messages.some((message) =>
    message.role === "assistant" && message.parts.some((part) =>
      part.type === "text" && part.text === "Follow-up answer.")));
  assert.equal(model.doStreamCalls.length, 2);
});

test("a fresh running session still blocks a second message", { timeout: 5_000 }, async () => {
  const model = new MockLanguageModelV4({ doStream: async () => answerStep("Unexpected.") });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      generalMode: true,
      model,
      initialRunningAgeMs: 1_000,
      expectedStatus: 409,
    }),
  );
  assert.match(result.body, /already processing/i);
  assert.equal(model.doStreamCalls.length, 0);
});

test("a failed cleanup leaves the original error visible and stale recovery unblocks the chat", { timeout: 5_000 }, async () => {
  let failedCheckpoint = false;
  let calls = 0;
  const model = new MockLanguageModelV4({
    doStream: async () => answerStep(++calls === 1 ? "First answer." : "Recovered answer."),
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      followUpQuestion: "What is 3 + 3?",
      followUpRunningAgeMs: STALE_CHAT_RUN_MS + 1_000,
      generalMode: true,
      model,
      databaseFailure: ({ phase }) => {
        if (phase === "release") return databaseUnavailable();
        if (phase === "checkpoint" && !failedCheckpoint) {
          failedCheckpoint = true;
          return databaseUnavailable();
        }
      },
    }),
  );
  assert.match(result.body, /First answer\./);
  assert.match(result.body, /response could not be confirmed as saved/i);
  assert.equal(result.row?.status, "running");
  assert.ok(result.logs.some((entry) =>
    entry.event === "chat.session.persistence.error" && entry.operation === "release"));
  assert.match(result.followUp?.body ?? "", /Recovered answer\./);
  assert.equal(result.followUp?.row?.status, "ready");
});

test("a stale run is recoverable and its late writes cannot affect the new run", { timeout: 5_000 }, async () => {
  const model = new MockLanguageModelV4({
    doStream: async () => {
      const { finishChatRun, releaseFailedChatRun } = await import("../lib/chat-session-store");
      await releaseFailedChatRun("00000000-0000-4000-8000-000000000001", null, "stale-message");
      await assert.rejects(finishChatRun({
        chatId: "00000000-0000-4000-8000-000000000001",
        userId: null,
        runMessageId: "stale-message",
        messages: [{ id: "old-answer", role: "assistant", parts: [{ type: "text", text: "Stale answer." }] }],
        stepCount: 1,
        runTokenCount: 0,
      }), /checkpoint could not be saved/);
      return answerStep("New answer.");
    },
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      generalMode: true,
      model,
      initialRunningAgeMs: STALE_CHAT_RUN_MS + 1_000,
    }),
  );
  assert.match(result.body, /New answer\./);
  assert.equal(result.row?.status, "ready");
  assert.equal(result.row?.messages.some((message) => message.id === "old-answer"), false);
  assert.equal(model.doStreamCalls.length, 1);
});

test("a failed partial-answer checkpoint preserves the original provider failure", { timeout: 5_000 }, async () => {
  const model = new MockLanguageModelV4({
    doStream: async () => partialAnswerThen500("Partial output."),
  });
  let partialWriteAttempted = false;
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      model,
      generalMode: true,
      databaseFailure: ({ phase, messages }) => {
        if (phase !== "checkpoint") return;
        partialWriteAttempted = messages.some((message) =>
          message.role === "assistant" && message.parts.some((part) =>
            part.type === "text" && part.text === "Partial output."));
        return databaseUnavailable();
      },
    }),
  );

  assert.match(result.body, /Partial output\./);
  assert.match(result.body, /unexpected error/i);
  assert.match(result.body, /data: \[DONE\]\s*$/);
  assert.ok(result.events.some((event) =>
    event.type === "error" &&
    event.errorText === "The response could not be confirmed as saved. Check your chat history before continuing."));
  assert.doesNotMatch(result.body, /private database failure|private provider failure/);
  assert.equal(model.doStreamCalls.length, 1);
  assert.equal(partialWriteAttempted, true);
  assert.equal(result.row?.status, "ready");
  assert.ok(result.logs.some((entry) =>
    entry.event === "chat.generation.error" && entry.providerErrorStatusCode === 500));
  assert.ok(result.logs.some((entry) =>
    entry.event === "chat.session.persistence.error" && entry.operation === "checkpoint"));
});

test("a failed final tool-result checkpoint releases the session without saving the result", { timeout: 5_000 }, async () => {
  let calls = 0;
  let callsAtCheckpoint = 0;
  const model = new MockLanguageModelV4({
    doStream: async () => ++calls === 1
      ? toolCallStep("calculator", "db-test-calculator", { expression: "2 + 2" })
      : answerStep("The answer is 4."),
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      model,
      generalMode: true,
      databaseFailure: ({ phase, messages }) => {
        if (phase === "checkpoint" && messages.some((message) =>
          message.parts.some((part) => part.type === "tool-calculator"))) {
          callsAtCheckpoint = model.doStreamCalls.length;
          return databaseUnavailable();
        }
      },
    }),
  );

  assert.equal(model.doStreamCalls.length, 2);
  assert.equal(callsAtCheckpoint, 2);
  assert.ok(result.events.some((event) => event.type === "tool-output-available"));
  assert.match(result.body, /data: \[DONE\]\s*$/);
  assert.match(result.body, /response could not be confirmed as saved/i);
  assert.equal(result.row?.status, "ready");
  assert.equal(result.row?.messages.some((message) =>
    message.parts.some((part) => part.type === "tool-calculator")), false);
  assert.ok(result.logs.some((entry) =>
    entry.event === "chat.session.persistence.error" && entry.operation === "checkpoint"));
});

test("the chat route preserves a tool result when continuation returns 500 before streaming", { timeout: 5_000 }, async () => {
  let modelCalls = 0;
  const model = new MockLanguageModelV4({
    doStream: async () => {
      modelCalls += 1;
      if (modelCalls === 1) {
        return toolCallStep("calculator", "calculator-result", {
          expression: "2 + 2",
        });
      }
      throw provider500();
    },
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      model,
      generalMode: true,
    }),
  );

  assert.equal(model.doStreamCalls.length, 2);
  assertClosedStream(result);
  assert.match(result.body, /successful tool result/i);
  assert.match(result.body, /model could not finish/i);
  assert.match(result.body, /calculator/);
  assert.match(result.body, /4/);
  assert.doesNotMatch(result.body, /private provider failure/);
  assert.ok(result.row?.messages.some((message) =>
    message.role === "assistant" && message.parts.some((part) =>
      part.type === "tool-calculator" && part.state === "output-available" &&
      JSON.stringify(part.output).includes("4"))));
  assert.ok(result.events.some((event) => event.type === "tool-output-available"));
  assert.ok(result.logs.some((entry) =>
    entry.event === "agent.tool_result.fallback_used" &&
    entry.reason === "continuation-error"));
});

test("the production route stops invalid-tool corrections at the configured limit", async () => {
  let modelCalls = 0;
  const model = new MockLanguageModelV4({
    doStream: async () => {
      modelCalls += 1;
      return toolCallStep("calculator", `invalid-${modelCalls}`, {
        expression: 4,
      });
    },
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      model,
      generalMode: true,
    }),
  );
  const repairs = result.logs.filter((entry) =>
    entry.event === "agent.tool_call.repaired");

  assert.equal(model.doStreamCalls.length, MAX_TOOL_REPAIR_ATTEMPTS);
  assert.equal(repairs.length, MAX_TOOL_REPAIR_ATTEMPTS);
  assert.ok(repairs.at(-1)?.exhausted);
  assert.ok(result.logs.some((entry) =>
    entry.event === "agent.tool_call.correction_limit_reached"));
  assert.match(result.body, /two corrections/i);
});

test("the production route persists a partial response when the step limit is reached", async () => {
  let modelCalls = 0;
  const model = new MockLanguageModelV4({
    doStream: async () => {
      modelCalls += 1;
      return toolCallStep("calculator", `step-${modelCalls}`, {
        expression: `${modelCalls} + 1`,
      });
    },
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      model,
      generalMode: true,
    }),
  );

  assert.equal(model.doStreamCalls.length, MAX_TOOL_STEPS);
  assert.ok(result.logs.some((entry) =>
    entry.event === "agent.run.step_limit_exceeded"));
  assert.match(result.body, /step limit/i);
  assert.ok(result.row);
  assert.equal(result.row?.status, "ready");
  assert.ok(result.row?.step_count >= MAX_TOOL_STEPS);
});

test("the production route stops and checkpoints when the cumulative token budget is exhausted", async () => {
  const model = new MockLanguageModelV4({
    doStream: [toolCallStep("calculator", "budget-call", {
      expression: "2 + 2",
    }, MAX_RUN_TOKENS)],
  });
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      model,
      generalMode: true,
    }),
  );

  assert.equal(model.doStreamCalls.length, 1);
  assert.ok(result.logs.some((entry) =>
    entry.event === "agent.run.token_budget_exceeded"));
  assert.match(result.body, /token budget/i);
  assert.ok(result.row);
  assert.equal(result.row?.status, "ready");
  assert.ok(result.row?.run_token_count >= MAX_RUN_TOKENS);
});

test("the production route records user cancellation and preserves streamed partial text", async () => {
  const controller = new AbortController();
  const model = stalledAnswerModel();
  const abortTimer = setTimeout(() => controller.abort(), 25);
  let result: Awaited<ReturnType<typeof runChatRoute>>;
  try {
    result = await inTestEnvironment(() =>
      runChatRoute({
        question: "Explain a JavaScript closure.",
        model,
        generalMode: true,
        signal: controller.signal,
      }),
    );
  } finally {
    clearTimeout(abortTimer);
  }

  assert.match(result.body, /Partial answer\./);
  assert.ok(result.logs.some((entry) =>
    entry.event === "chat.question.completed" &&
    entry.status === "aborted"));
  assert.equal(result.logs.some((entry) =>
    entry.event === "agent.run.wall_clock_exceeded"), false);
});

test("the production route reports its wall-clock timeout and stores partial output", async () => {
  const model = stalledAnswerModel();
  const result = await inTestEnvironment(() =>
    runChatRoute({
      question: "What is 2 + 2?",
      model,
      generalMode: true,
      maxRunWallClockMs: 20,
    }),
  );

  assert.equal(model.doStreamCalls.length, 1);
  assert.match(result.body, /1-second time limit/i);
  assert.match(result.body, /Partial answer\./);
  assert.ok(result.row?.messages.some((message) =>
    message.role === "assistant" &&
    message.parts.some((part) =>
      part.type === "text" && part.text.includes("Partial answer."))));
  assert.ok(result.logs.some((entry) =>
    entry.event === "agent.run.wall_clock_exceeded"));
  assert.ok(result.logs.some((entry) =>
    entry.event === "chat.question.completed" &&
    entry.status === "failed"));
});

test("agent evaluation reports honest scores and traces isolated approvals and retries", () => {
  const child = spawnSync(
    process.execPath,
    ["--import", "tsx", "eval/run-agent-evaluation.ts", "--json"],
    {
      encoding: "utf8",
      timeout: 20_000,
      env: { ...process.env, AGENT_FAULT_MODE: "http-500", AGENT_FAULT_RATE: "1" },
    },
  );
  assert.ifError(child.error);
  assert.equal(child.status, 0, child.stderr);
  const report: {
    results: Result[];
    passed: number;
    blocked: number;
    failed: number;
    score: number;
  } = JSON.parse(child.stdout);
  assert.deepEqual(report.results.map(({ id }) => id), agentTasks.map(({ id }) => id));
  assert.equal(report.failed, 0);
  assert.equal(report.passed, report.results.filter(({ status }) => status === "PASS").length);
  assert.equal(report.blocked, report.results.filter(({ status }) => status === "BLOCKED").length);
  assert.equal(report.score, report.passed / 10 * 100);
  for (const id of ["A1", "A3", "A5", "A6", "A10"]) {
    assert.equal(report.results.find((result) => result.id === id)?.status, "PASS", id);
  }
  const documentTrace = report.results.find(({ id }) => id === "A3")?.trace;
  assert.deepEqual(documentTrace?.filter(({ event }) => event === "tool_call" || event === "tool_result")
    .map(({ event, tool }) => `${event}:${tool}`), ["tool_call:search_docs", "tool_result:search_docs"]);
  assert.deepEqual(documentTrace?.find(({ event }) => event === "tool_call")?.input, {
    query: agentTasks.find(({ id }) => id === "A3")?.input,
    top_k: 5,
  });
  const timeout = report.results.find(({ id }) => id === "A7");
  assert.equal(timeout?.status, "PASS");
  assert.equal(timeout.trace.filter(({ event }) => event === "weather_attempt").length, 3);

  const sequence = report.results.find(({ id }) => id === "A5")?.trace
    .filter(({ event }) => event === "tool_call" || event === "tool_result")
    .map(({ event, tool }) => `${event}:${tool}`);
  assert.deepEqual(sequence, [
    "tool_call:get_record",
    "tool_result:get_record",
    "tool_call:calculator",
    "tool_result:calculator",
  ]);
  const invalid = report.results.find(({ id }) => id === "A6")?.trace;
  assert.ok(invalid?.some(({ event, tool }) => event === "tool_error" && tool === "calculator"));
  assert.equal(invalid?.some(({ event, tool }) => event === "tool_result" && tool === "calculator"), false);
  const repairs = invalid?.find(({ event }) => event === "repairs")?.output;
  assert.ok(Array.isArray(repairs));
  assert.equal(repairs.length, 2);
  assert.equal(repairs.at(-1)?.exhausted, true);
  const citations = report.results.find(({ id }) => id === "A3")?.trace
    .find(({ event }) => event === "citations")?.output;
  assert.ok(Array.isArray(citations));
  assert.equal(citations[0]?.sourceFile, "js-intro.pdf");
  assert.equal(citations[0]?.pageNumber, 17);

  for (const [id, opened] of [["A8", false], ["A9", true]] as const) {
    const result = report.results.find((item) => item.id === id);
    assert.equal(result?.status, "PASS");
    const before = result.trace.find(({ event }) => event === "record_before_decision")?.output;
    const after = result.trace.find(({ event }) => event === "record_after_decision")?.output;
    assert.ok(before && typeof before === "object");
    assert.ok(after && typeof after === "object");
    assert.deepEqual(after, { ...before, opened });
    assert.ok(result.trace.findIndex(({ event }) => event === "approval_request") <
      result.trace.findIndex(({ event }) => event === "approval_decision"));
    assert.equal(result.trace.filter(({ event }) => event === "approved_execution").length, id === "A8" ? 1 : 0);
    const restored = result.trace.find(({ event }) => event === "record_restored")?.output;
    assert.ok(restored && typeof restored === "object");
    assert.equal("opened" in restored && restored.opened, false);
  }
});
