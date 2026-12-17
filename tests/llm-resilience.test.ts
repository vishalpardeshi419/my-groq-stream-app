import assert from "node:assert/strict";
import test from "node:test";
import {
  getProviderFaultInjectorFromEnv,
  getProviderErrorDetails,
  getProviderRetryAfterMs,
  ProviderRateLimitError,
  PROVIDER_RATE_LIMIT_MESSAGE,
  isTransientProviderError,
  runWithProviderFallback,
  streamLlm,
} from "../lib/llm";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { mock } from "node:test";
import { withChatTestOverrides } from "../lib/chat-test-context";
import { NO_DOCUMENT_ANSWER } from "../lib/rag/answer";

test("provider retry classification limits fallback to transient failures", () => {
  assert.equal(isTransientProviderError({ statusCode: 429 }), true);
  assert.equal(isTransientProviderError({ status: 503 }), true);
  assert.equal(isTransientProviderError({ code: "ETIMEDOUT" }), true);
  assert.equal(isTransientProviderError({ statusCode: 400 }), false);
  assert.equal(isTransientProviderError(new Error("invalid request")), false);
  assert.equal(
    getProviderErrorDetails({
      statusCode: 413,
      message: "Input token context length exceeded.",
    }).providerErrorCategory,
    "token-limit",
  );
  assert.equal(
    getProviderErrorDetails({ name: "TimeoutError", message: "Timed out." })
      .providerErrorCategory,
    "timeout",
  );
  assert.equal(
    getProviderErrorDetails({ code: "ECONNRESET", message: "Disconnected." })
      .providerErrorCategory,
    "network",
  );
});

test("provider retry-after values accept headers and milliseconds", () => {
  assert.equal(
    getProviderRetryAfterMs(
      { responseHeaders: { "Retry-After": "2" } },
      0,
    ),
    2_000,
  );
  assert.equal(
    getProviderRetryAfterMs(
      { headers: { "retry-after-ms": "1250" } },
      0,
    ),
    1_250,
  );
});

test("provider chaos mode can deterministically inject an upstream 500", () => {
  const injectFault = getProviderFaultInjectorFromEnv(
    { LLM_FAULT_MODE: "http-500", LLM_FAULT_RATE: "1" },
    () => 0,
  );
  assert.ok(injectFault);
  const error = injectFault();
  assert.ok(error instanceof Error);
  assert.equal(isTransientProviderError(error), true);

  const disabled = getProviderFaultInjectorFromEnv(
    { LLM_FAULT_MODE: "http-500", LLM_FAULT_RATE: "0" },
    () => 0,
  );
  assert.equal(disabled, undefined);
});

test("provider chaos mode injects a long Retry-After 429 and fails fast", async () => {
  const injectFault = getProviderFaultInjectorFromEnv(
    {
      LLM_FAULT_MODE: "rate-limit-long",
      LLM_FAULT_RATE: "1",
      LLM_FAULT_RETRY_AFTER_MS: "60000",
    },
    () => 0,
  );
  assert.ok(injectFault);
  const providerError = injectFault();
  assert.ok(providerError instanceof Error);
  assert.equal(getProviderRetryAfterMs(providerError), 60_000);

  const waits: number[] = [];
  await assert.rejects(
    runWithProviderFallback(
      { prompt: "test" },
      async () => {
        throw providerError;
      },
      undefined,
      () => {},
      {
        retryBudgetMs: 1_000,
        sleep: async (milliseconds) => {
          waits.push(milliseconds);
        },
      },
    ),
    (error: unknown) =>
      error instanceof ProviderRateLimitError &&
      error.retryAfterMs === 60_000 &&
      error.remainingBudgetMs <= 1_000,
  );
  assert.deepEqual(waits, []);
});

test("injected provider 500 recovers through the configured fallback", async () => {
  const injectFault = getProviderFaultInjectorFromEnv(
    { LLM_FAULT_MODE: "http-500", LLM_FAULT_RATE: "1" },
    () => 0,
  );
  assert.ok(injectFault);
  let primaryCalls = 0;
  let fallbackCalls = 0;
  let fallbackReason: unknown;

  const result = await runWithProviderFallback(
    { prompt: "test" },
    async () => {
      primaryCalls += 1;
      throw injectFault();
    },
    async () => {
      fallbackCalls += 1;
      return "recovered";
    },
    (error) => {
      fallbackReason = error;
    },
    { maxRetries: 0 },
  );

  assert.equal(result, "recovered");
  assert.equal(primaryCalls, 1);
  assert.equal(fallbackCalls, 1);
  assert.equal(getProviderErrorDetails(fallbackReason).providerErrorStatusCode, 500);
});

test("fallback receives the exact same messages and tool schemas", async () => {
  const params = {
    messages: [{ role: "assistant", content: "Use the same tool call." }],
    tools: { search_docs: { inputSchema: { type: "object" } } },
  };
  const events: string[] = [];
  const retries: Array<{ attempt: number; delayMs: number }> = [];
  let primaryParams: typeof params | undefined;
  let fallbackParams: typeof params | undefined;

  const result = await runWithProviderFallback(
    params,
    async (receivedParams) => {
      primaryParams = receivedParams;
      throw Object.assign(new Error("rate limited"), { statusCode: 429 });
    },
    async (receivedParams) => {
      fallbackParams = receivedParams;
      return "recovered";
    },
    () => events.push("fallback"),
    {
      backoffBaseMs: 10,
      jitterMs: 5,
      random: () => 0.5,
      sleep: async () => {},
      onRetry: (_error, attempt, delayMs) =>
        retries.push({ attempt, delayMs }),
    },
  );

  assert.equal(result, "recovered");
  assert.equal(primaryParams, params);
  assert.equal(fallbackParams, params);
  assert.deepEqual(events, ["fallback"]);
  assert.deepEqual(retries, [
    { attempt: 1, delayMs: 12 },
    { attempt: 2, delayMs: 22 },
  ]);
});

test("non-transient provider errors are not sent to fallback", async () => {
  let fallbackCalls = 0;
  const error = Object.assign(new Error("invalid request"), {
    statusCode: 400,
  });

  await assert.rejects(
    runWithProviderFallback(
      { prompt: "hello" },
      async () => {
        throw error;
      },
      async () => {
        fallbackCalls += 1;
        return "unexpected";
      },
      () => {},
    ),
    error,
  );
  assert.equal(fallbackCalls, 0);
});

test("provider retries honor Retry-After and pace each attempted request", async () => {
  const waits: number[] = [];
  let primaryCalls = 0;
  let beforeCallCount = 0;
  const result = await runWithProviderFallback(
    { prompt: "hello" },
    async () => {
      primaryCalls += 1;
      if (primaryCalls === 1) {
        throw Object.assign(new Error("rate limited"), {
          statusCode: 429,
          responseHeaders: { "retry-after": "2" },
        });
      }
      return "recovered";
    },
    undefined,
    () => {},
    {
      beforeCall: async () => {
        beforeCallCount += 1;
      },
      sleep: async (milliseconds) => {
        waits.push(milliseconds);
      },
    },
  );

  assert.equal(result, "recovered");
  assert.equal(primaryCalls, 2);
  assert.equal(beforeCallCount, 2);
  assert.deepEqual(waits, [2_000]);
});

test("answer streams emit a time-to-first-token event attributed to answer generation", async () => {
  const env: Record<string, string | undefined> = process.env;
  const previousNodeEnv = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
  const logs: Record<string, unknown>[] = [];
  mock.method(console, "info", (...args: unknown[]) => {
    if (typeof args[0] === "string") {
      const parsed = JSON.parse(args[0]) as unknown;
      if (parsed && typeof parsed === "object") {
        logs.push(parsed as Record<string, unknown>);
      }
    }
  });
  const model = new MockLanguageModelV4({
    doStream: async () => ({
      stream: simulateReadableStream({
        chunks: [
          { type: "stream-start" as const, warnings: [] },
          { type: "text-start" as const, id: "answer" },
          { type: "text-delta" as const, id: "answer", delta: "Hello" },
          { type: "text-end" as const, id: "answer" },
          {
            type: "finish" as const,
            usage: {
              inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 },
              outputTokens: { total: 1, text: 1, reasoning: 0 },
            },
            finishReason: { unified: "stop" as const, raw: "stop" },
          },
        ],
      }),
    }),
  });
  await withChatTestOverrides({ model }, async () => {
    const result = streamLlm({
      requestId: "ttft-request",
      chatId: "ttft-chat",
      estimatedInputTokens: 10,
      modelPurpose: "answer",
      system: "Answer briefly.",
      messages: [{ role: "user", content: "Hello" }],
    });
    let text = "";
    for await (const delta of result.textStream) text += delta;
    assert.equal(text, "Hello");
  });
  const ttft = logs.find((entry) => entry.event === "llm.time_to_first_token");
  assert.ok(ttft);
  assert.equal(ttft.modelPurpose, "answer");
  assert.equal(typeof ttft.timeToFirstTokenMs, "number");
  } finally {
    mock.restoreAll();
    if (previousNodeEnv === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = previousNodeEnv;
  }
});

test("a long Retry-After fails fast without waiting or using fallback", async () => {
  const waits: number[] = [];
  const decisions: Array<{
    attempt: number;
    retryAfterMs?: number;
    delayMs: number;
    remainingBudgetMs?: number;
    decision: "wait" | "fallback" | "fail-fast";
  }> = [];
  const startedAt = Date.now();
  let fallbackCalls = 0;
  const providerError = Object.assign(
    new Error(
      "Rate limit exceeded; Authorization: Bearer gsk_secret-value and api_key=another-secret",
    ),
    {
      statusCode: 429,
      code: "rate_limit_exceeded",
      responseHeaders: { "retry-after-ms": "678000" },
    },
  );

  await assert.rejects(
    runWithProviderFallback(
      { prompt: "What do the this keyword, closures, and hoisting do?" },
      async () => {
        throw providerError;
      },
      async () => {
        fallbackCalls += 1;
        return "unexpected fallback";
      },
      () => {},
      {
        retryBudgetMs: 1_000,
        sleep: async (milliseconds) => {
          waits.push(milliseconds);
        },
        onRetryDecision: (decision, error) => {
          assert.equal(error, providerError);
          decisions.push(decision);
        },
      },
    ),
    (error: unknown) => {
      assert.ok(error instanceof ProviderRateLimitError);
      assert.equal(error.message, PROVIDER_RATE_LIMIT_MESSAGE);
      assert.notEqual(error.message, NO_DOCUMENT_ANSWER);
      assert.equal(error.retryAfterMs, 678_000);
      assert.equal(error.cause, providerError);
      return true;
    },
  );

  assert.ok(Date.now() - startedAt < 2_000);
  assert.deepEqual(waits, []);
  assert.equal(fallbackCalls, 0);
  assert.equal(decisions.length, 1);
  assert.equal(decisions[0]?.decision, "fail-fast");
  assert.equal(decisions[0]?.retryAfterMs, 678_000);
  const providerDetails = getProviderErrorDetails(
    new ProviderRateLimitError(678_000, 1_000, providerError),
  );
  assert.equal(providerDetails.providerErrorStatusCode, 429);
  assert.equal(providerDetails.providerErrorCode, "rate_limit_exceeded");
  assert.equal(providerDetails.providerErrorCategory, "rate-limit");
  assert.ok(providerDetails.providerErrorMessage?.includes("[REDACTED]"));
  assert.equal(providerDetails.providerErrorMessage?.includes("gsk_secret-value"), false);
  assert.equal(providerDetails.providerErrorMessage?.includes("another-secret"), false);
});

test("a long Retry-After on a non-rate-limit error can use the configured fallback", async () => {
  let fallbackCalls = 0;
  let fallbackEvents = 0;
  const decisions: string[] = [];
  const result = await runWithProviderFallback(
    { prompt: "hello" },
    async () => {
      throw Object.assign(new Error("upstream unavailable"), {
        statusCode: 503,
        responseHeaders: { "retry-after-ms": "678000" },
      });
    },
    async () => {
      fallbackCalls += 1;
      return "fallback answer";
    },
    () => {
      fallbackEvents += 1;
    },
    {
      retryBudgetMs: 1_000,
      onRetryDecision: ({ decision }) => decisions.push(decision),
      backoffBaseMs: 1_000,
      jitterMs: 0,
    },
  );

  assert.equal(result, "fallback answer");
  assert.equal(fallbackCalls, 1);
  assert.equal(fallbackEvents, 1);
  assert.deepEqual(decisions, ["fallback"]);
});
