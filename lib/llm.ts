import { groq } from "@ai-sdk/groq";
import { createOpenAI } from "@ai-sdk/openai";
import { streamText, wrapLanguageModel } from "ai";
import type { LanguageModelMiddleware } from "ai";
import { randomUUID } from "node:crypto";
import { getChatTestOverrides } from "@/lib/chat-test-context";
import { estimateLlmCost, recordRequestTraceEvent } from "@/lib/request-traces";
import {
  storeRuntimeLog,
  type RuntimeLogEntry,
} from "@/lib/runtime-logs";

const MODEL_ID = "openai/gpt-oss-120b";
const FALLBACK_MODEL_ID = process.env.OPENAI_FALLBACK_MODEL ?? "gpt-4.1-mini";
const DEFAULT_PROVIDER_RETRY_BUDGET_MS = 25_000;
export const LLM_MAX_OUTPUT_TOKENS = 4_096;
export const PROVIDER_RATE_LIMIT_MESSAGE =
  "The service is busy, please try again shortly.";

const includeRawContent = process.env.LLM_LOG_CONTENT === "true";

type StreamLlmOptions = Omit<
  Parameters<typeof streamText>[0],
  "model" | "prompt" | "messages"
> & {
  messages: NonNullable<Parameters<typeof streamText>[0]["messages"]>;
  chatId: string;
  estimatedInputTokens: number;
  requestId: string;
  providerRetryBudgetMs?: number;
  beforeProviderRequest?: () => Promise<void>;
  onProviderRetry?: (attempt: number, delayMs: number) => void;
  getStepDiagnostics?: () => ProviderStepDiagnostics;
  modelPurpose?: "planning" | "retrieval" | "answer";
};

export type ProviderStepDiagnostics = {
  agentStepNumber?: number;
  toolAlreadySucceeded?: boolean;
  estimatedInputTokens?: number;
};

type ProviderErrorCategory =
  | "rate-limit"
  | "token-limit"
  | "timeout"
  | "network"
  | "provider-error";

type ProviderErrorLike = {
  name?: unknown;
  message?: unknown;
  status?: unknown;
  statusCode?: unknown;
  code?: unknown;
  cause?: unknown;
};

function getProviderErrorChain(error: unknown) {
  const chain: ProviderErrorLike[] = [];
  const visited = new Set<object>();
  let current = error;
  while (current && typeof current === "object" && !visited.has(current)) {
    visited.add(current);
    const candidate = current as ProviderErrorLike;
    chain.push(candidate);
    current = candidate.cause;
  }
  return chain;
}

function sanitizeProviderErrorMessage(message: string) {
  return message
    .replace(/\bBearer\s+[^\s,;]+/gi, "Bearer [REDACTED]")
    .replace(/\b(?:gsk_|sk-)[A-Za-z0-9_-]{8,}\b/g, "[REDACTED]")
    .replace(
      /\b((?:api[_ -]?key|authorization|access[_ -]?token)\s*[:=]\s*)["']?[^"'\s,;]+/gi,
      "$1[REDACTED]",
    )
    .replace(/(https?:\/\/[^\s?]+)\?[^\s]+/gi, "$1?[REDACTED]")
    .slice(0, 512);
}

export function getProviderErrorDetails(error: unknown) {
  const chain = getProviderErrorChain(error);
  const status = chain
    .map((candidate) =>
      typeof candidate.statusCode === "number"
        ? candidate.statusCode
        : candidate.status,
    )
    .find((value): value is number => typeof value === "number");
  const code = [...chain]
    .reverse()
    .find((candidate) => typeof candidate.code === "string")?.code;
  const message = [...chain]
    .reverse()
    .find((candidate) => typeof candidate.message === "string")?.message;
  const errorName = chain.find(
    (candidate) => typeof candidate.name === "string",
  )?.name;
  const codeText = typeof code === "string" ? code : "";
  const messageText = typeof message === "string" ? message : "";
  let category: ProviderErrorCategory = "provider-error";

  if (status === 429) {
    category = "rate-limit";
  } else if (
    status === 408 ||
    errorName === "TimeoutError" ||
    ["ETIMEDOUT", "ESOCKETTIMEDOUT"].includes(codeText)
  ) {
    category = "timeout";
  } else if (
    /token|context.length|prompt.length/i.test(`${codeText} ${messageText}`)
  ) {
    category = "token-limit";
  } else if (
    ["ECONNRESET", "EAI_AGAIN", "ENOTFOUND", "ECONNREFUSED"].includes(codeText)
  ) {
    category = "network";
  }

  return {
    providerErrorStatusCode: status,
    providerErrorCode:
      typeof code === "string" ? sanitizeProviderErrorMessage(code).slice(0, 100) : undefined,
    providerErrorMessage:
      typeof message === "string"
        ? sanitizeProviderErrorMessage(message)
        : undefined,
    providerErrorCategory: category,
  };
}

export class ProviderRateLimitError extends Error {
  readonly statusCode = 429;

  constructor(
    readonly retryAfterMs: number | undefined,
    readonly remainingBudgetMs: number,
    cause?: unknown,
  ) {
    super(PROVIDER_RATE_LIMIT_MESSAGE, { cause });
    this.name = "ProviderRateLimitError";
  }
}

export function isProviderRateLimitError(error: unknown) {
  const visited = new Set<object>();
  let current = error;
  while (current && typeof current === "object" && !visited.has(current)) {
    visited.add(current);
    if (current instanceof ProviderRateLimitError) return true;

    const candidate = current as {
      status?: unknown;
      statusCode?: unknown;
      cause?: unknown;
    };
    if (candidate.statusCode === 429 || candidate.status === 429) return true;
    current = candidate.cause;
  }
  return false;
}

function getHeaderValue(headers: unknown, name: string) {
  if (!headers || typeof headers !== "object") return undefined;
  const headerReader = headers as { get?: (key: string) => unknown };
  if (typeof headerReader.get === "function") {
    const value = headerReader.get(name);
    if (typeof value === "string") return value;
  }

  const entry = Object.entries(headers).find(
    ([key]) => key.toLowerCase() === name,
  );
  return typeof entry?.[1] === "string" ? entry[1] : undefined;
}

function parseRetryAfter(value: string | undefined, now: number) {
  if (!value?.trim()) return undefined;
  const numericValue = Number(value);
  if (Number.isFinite(numericValue) && numericValue >= 0) {
    return numericValue * 1_000;
  }
  const timestamp = Date.parse(value);
  return Number.isFinite(timestamp) ? Math.max(0, timestamp - now) : undefined;
}

export function getProviderRetryAfterMs(
  error: unknown,
  now: number = Date.now(),
) {
  const visited = new Set<object>();
  let current = error;
  while (current && typeof current === "object" && !visited.has(current)) {
    visited.add(current);
    const candidate = current as {
      responseHeaders?: unknown;
      headers?: unknown;
      response?: { headers?: unknown };
      cause?: unknown;
    };
    const sources = [
      candidate.responseHeaders,
      candidate.headers,
      candidate.response?.headers,
    ];

    for (const headers of sources) {
      const retryAfterMs = getHeaderValue(headers, "retry-after-ms");
      const parsedRetryAfterMs = retryAfterMs
        ? Number(retryAfterMs)
        : Number.NaN;
      if (Number.isFinite(parsedRetryAfterMs) && parsedRetryAfterMs >= 0) {
        return parsedRetryAfterMs;
      }
      const retryAfter = parseRetryAfter(
        getHeaderValue(headers, "retry-after"),
        now,
      );
      if (retryAfter !== undefined) return retryAfter;
    }

    current = candidate.cause;
  }
  return undefined;
}

export function isTransientProviderError(error: unknown) {
  if (!error || typeof error !== "object") return false;
  const candidate = error as {
    status?: unknown;
    statusCode?: unknown;
    name?: unknown;
    code?: unknown;
  };
  const status =
    typeof candidate.statusCode === "number"
      ? candidate.statusCode
      : candidate.status;
  return (
    status === 429 ||
    (typeof status === "number" && status >= 500) ||
    candidate.name === "TimeoutError" ||
    ["ECONNRESET", "ETIMEDOUT", "EAI_AGAIN"].includes(
      typeof candidate.code === "string" ? candidate.code : "",
    )
  );
}

export function getProviderFaultInjectorFromEnv(
  env: Record<string, string | undefined> = process.env,
  random: () => number = Math.random,
) {
  const mode = env.LLM_FAULT_MODE;
  const rate = Number(env.LLM_FAULT_RATE ?? "0");
  if (
    !["http-500", "rate-limit", "rate-limit-long"].includes(mode ?? "") ||
    !Number.isFinite(rate) ||
    rate <= 0 ||
    rate > 1
  ) {
    return undefined;
  }

  return () => {
    if (random() >= rate) return undefined;
    const statusCode = mode === "http-500" ? 500 : 429;
    const error = Object.assign(
      new Error(`Simulated provider HTTP ${statusCode}.`),
      { statusCode },
    );
    if (mode === "rate-limit-long") {
      const retryAfterMs = Number(env.LLM_FAULT_RETRY_AFTER_MS ?? "60000");
      if (Number.isFinite(retryAfterMs) && retryAfterMs >= 0) {
        Object.assign(error, {
          responseHeaders: { "retry-after-ms": String(retryAfterMs) },
        });
      }
    }
    return error;
  };
}

export async function runWithProviderFallback<Params, Result>(
  params: Params,
  primaryCall: (params: Params) => PromiseLike<Result>,
  fallbackCall: ((params: Params) => PromiseLike<Result>) | undefined,
  onFallback: (error: unknown) => void,
  options: {
    maxRetries?: number;
    backoffBaseMs?: number;
    jitterMs?: number;
    maxBackoffMs?: number;
    random?: () => number;
    sleep?: (milliseconds: number, signal?: AbortSignal) => Promise<void>;
    signal?: AbortSignal;
    retryBudgetMs?: number;
    beforeCall?: () => Promise<void>;
    onRetry?: (error: unknown, attempt: number, delayMs: number) => void;
    onRetryDecision?: (decision: {
      attempt: number;
      retryAfterMs?: number;
      delayMs: number;
      remainingBudgetMs?: number;
      decision: "wait" | "fallback" | "fail-fast";
    }, error: unknown) => void;
  } = {},
): Promise<Result> {
  const maxRetries = options.maxRetries ?? 2;
  const backoffBaseMs = options.backoffBaseMs ?? 500;
  const jitterMs = options.jitterMs ?? 250;
  const maxBackoffMs = options.maxBackoffMs ?? 30_000;
  const random = options.random ?? Math.random;
  const retryDeadline =
    options.retryBudgetMs === undefined
      ? undefined
      : Date.now() + Math.max(0, options.retryBudgetMs);
  const wait =
    options.sleep ??
    ((milliseconds: number, signal?: AbortSignal) =>
      new Promise<void>((resolve, reject) => {
        if (signal?.aborted) {
          reject(signal.reason);
          return;
        }
        const timer = setTimeout(() => {
          signal?.removeEventListener("abort", onAbort);
          resolve();
        }, milliseconds);
        const onAbort = () => {
          clearTimeout(timer);
          reject(signal?.reason);
        };
        signal?.addEventListener("abort", onAbort, { once: true });
      }));

  for (let attempt = 1; attempt <= maxRetries + 1; attempt += 1) {
    try {
      await options.beforeCall?.();
      return await primaryCall(params);
    } catch (error) {
      if (
        !isTransientProviderError(error) ||
        options.signal?.aborted
      ) {
        throw error;
      }
      const retryAfterMs = getProviderRetryAfterMs(error);
      const delayMs =
        retryAfterMs ??
        Math.min(
          maxBackoffMs,
          backoffBaseMs * 2 ** (attempt - 1) +
            Math.floor(random() * jitterMs),
        );
      const remainingBudgetMs =
        retryDeadline === undefined
          ? undefined
          : Math.max(0, retryDeadline - Date.now());
      const retryExceedsBudget =
        remainingBudgetMs !== undefined && delayMs > remainingBudgetMs;
      if (retryExceedsBudget) {
        const rateLimited = isRateLimitError(error);
        const decision =
          fallbackCall && !rateLimited ? "fallback" : "fail-fast";
        options.onRetryDecision?.({
          attempt,
          retryAfterMs,
          delayMs,
          remainingBudgetMs,
          decision,
        }, error);
        if (fallbackCall && !rateLimited) {
          onFallback(error);
          await options.beforeCall?.();
          return fallbackCall(params);
        }
        if (rateLimited) {
          throw new ProviderRateLimitError(
            retryAfterMs,
            remainingBudgetMs ?? 0,
            error,
          );
        }
        throw error;
      }
      if (attempt <= maxRetries) {
        options.onRetryDecision?.({
          attempt,
          retryAfterMs,
          delayMs,
          remainingBudgetMs,
          decision: "wait",
        }, error);
        options.onRetry?.(error, attempt, delayMs);
        await wait(delayMs, options.signal);
        continue;
      }
      if (!fallbackCall) {
        if (isRateLimitError(error)) {
          throw new ProviderRateLimitError(
            retryAfterMs,
            remainingBudgetMs ?? 0,
            error,
          );
        }
        throw error;
      }
      onFallback(error);
      await options.beforeCall?.();
      return fallbackCall(params);
    }
  }

  throw new Error("Provider retry limit was exhausted.");
}

function isRateLimitError(error: unknown) {
  if (!error || typeof error !== "object") return false;
  const candidate = error as { status?: unknown; statusCode?: unknown };
  return candidate.statusCode === 429 || candidate.status === 429;
}

function createResilientModel({
  requestId,
  chatId,
  providerRetryBudgetMs,
  onPrimaryCall,
  onFallback,
  beforeProviderRequest,
  onProviderRetry,
  getStepDiagnostics,
}: {
  requestId: string;
  chatId: string;
  providerRetryBudgetMs: number;
  onPrimaryCall: () => void;
  onFallback: (error: unknown) => void;
  beforeProviderRequest?: () => Promise<void>;
  onProviderRetry?: (attempt: number, delayMs: number) => void;
  getStepDiagnostics?: () => ProviderStepDiagnostics;
}) {
  const primary = groq(MODEL_ID);
  const fallback = process.env.OPENAI_API_KEY
    ? createOpenAI({ apiKey: process.env.OPENAI_API_KEY })(FALLBACK_MODEL_ID)
    : undefined;
  const injectFault = getProviderFaultInjectorFromEnv();
  const middleware: LanguageModelMiddleware = {
    specificationVersion: "v4",
    async wrapStream({ doStream, params, model }) {
      try {
        return await runWithProviderFallback(
          params,
          () => {
            onPrimaryCall();
            const injected = injectFault?.();
            if (injected) throw injected;
            return doStream();
          },
          fallback
            ? (sameParams) => fallback.doStream(sameParams)
            : undefined,
          onFallback,
          {
            signal: params.abortSignal,
            retryBudgetMs: providerRetryBudgetMs,
            beforeCall: beforeProviderRequest,
            onRetryDecision(decision, error) {
              logStructuredEvent("llm.provider.retry_decision", {
                requestId,
                chatId,
                provider: model.provider,
                model: model.modelId,
                fallbackConfigured: fallback !== undefined,
                ...getProviderErrorDetails(error),
                ...getStepDiagnostics?.(),
                ...decision,
              });
            },
            onRetry(error, attempt, delayMs) {
              onProviderRetry?.(attempt, delayMs);
              logStructuredEvent("llm.provider.retry", {
                requestId,
                chatId,
                provider: model.provider,
                model: model.modelId,
                attempt,
                delayMs,
                ...getProviderErrorDetails(error),
                ...getStepDiagnostics?.(),
              });
            },
          },
        );
      } catch (error) {
        logStructuredEvent("llm.provider.exhausted", {
          requestId,
          chatId,
          provider: model.provider,
          model: model.modelId,
          fallbackConfigured: fallback !== undefined,
          transient: isTransientProviderError(error),
          ...getProviderErrorDetails(error),
          ...getStepDiagnostics?.(),
        });
        throw error;
      }
    },
  };
  return wrapLanguageModel({ model: primary, middleware });
}

export function logStructuredEvent(
  event: string,
  details: Record<string, unknown>,
  _traceContent?: Record<string, unknown>,
) {
  void _traceContent;
  const traceId = typeof details.requestId === "string" ? details.requestId : undefined;
  const entry: RuntimeLogEntry = {
    id: randomUUID(),
    timestamp: new Date().toISOString(),
    event,
    ...details,
    ...(traceId ? { traceId } : {}),
  };
  recordRequestTraceEvent(entry);
  storeRuntimeLog(entry);
  console.info(JSON.stringify(entry));
}

function summarizeValue(value: unknown) {
  if (typeof value === "string") {
    return { type: "string", characters: value.length };
  }
  if (Array.isArray(value)) {
    return { type: "array", items: value.length };
  }
  if (value && typeof value === "object") {
    return { type: "object", keys: Object.keys(value) };
  }
  return { type: typeof value };
}

export function streamLlm({
  chatId,
  estimatedInputTokens,
  requestId,
  system,
  messages,
  onAbort,
  onChunk,
  onError,
  onFinish,
  onStepEnd,
  providerRetryBudgetMs,
  beforeProviderRequest,
  onProviderRetry,
  getStepDiagnostics,
  modelPurpose = "answer",
  ...options
}: StreamLlmOptions) {
  const startedAt = Date.now();
  const callId = randomUUID();
  let partialResponse = "";
  let partialResponseTruncated = false;
  let timeToFirstTokenMs: number | null = null;
  let activeProvider = "groq";
  let activeModel = MODEL_ID;
  const model = getChatTestOverrides()?.model ?? createResilientModel({
    requestId,
    chatId,
    providerRetryBudgetMs:
      providerRetryBudgetMs ?? DEFAULT_PROVIDER_RETRY_BUDGET_MS,
    onPrimaryCall() {
      activeProvider = "groq";
      activeModel = MODEL_ID;
    },
    onFallback(error) {
      activeProvider = "openai";
      activeModel = FALLBACK_MODEL_ID;
      logStructuredEvent("llm.provider.fallback", {
        callId,
        requestId,
        chatId,
        primaryProvider: "groq",
        primaryModel: MODEL_ID,
        fallbackProvider: "openai",
        fallbackModel: FALLBACK_MODEL_ID,
        ...getProviderErrorDetails(error),
        ...getStepDiagnostics?.(),
        compatibleToolSchemasForwarded: true,
      });
    },
    beforeProviderRequest,
    onProviderRetry,
    getStepDiagnostics,
  });

  logStructuredEvent("llm.request.started", {
    callId,
    requestId,
    chatId,
    modelPurpose,
    provider: "groq",
    model: MODEL_ID,
    estimatedInputTokens,
    system: includeRawContent
      ? system
      : summarizeValue(typeof system === "string" ? system : JSON.stringify(system)),
    messages: messages?.map((message) => ({
      role: message.role,
      content: includeRawContent
        ? message.content
        : summarizeValue(JSON.stringify(message.content)),
    })),
  }, { system, messages });

  return streamText({
    ...options,
    model,
    maxRetries: options.maxRetries ?? 0,
    maxOutputTokens: options.maxOutputTokens ?? LLM_MAX_OUTPUT_TOKENS,
    system,
    messages: messages ?? [],
    onChunk: async ({ chunk }) => {
      if (chunk.type === "text-delta") {
        if (timeToFirstTokenMs === null) {
          timeToFirstTokenMs = Math.max(0, Date.now() - startedAt);
          logStructuredEvent("llm.time_to_first_token", {
            callId,
            requestId,
            chatId,
            modelPurpose,
            timeToFirstTokenMs,
          });
        }
      }
      if (chunk.type === "text-delta" && process.env.TRACE_CAPTURE_CONTENT === "true") {
        const remaining = Math.max(0, 100_000 - partialResponse.length);
        partialResponse += chunk.text.slice(0, remaining);
        if (chunk.text.length > remaining) partialResponseTruncated = true;
      } else if (chunk.type === "tool-call") {
        logStructuredEvent("llm.tool.call", {
          callId,
          requestId,
          chatId,
          toolCallId: chunk.toolCallId,
          toolName: chunk.toolName,
          input: includeRawContent ? chunk.input : summarizeValue(chunk.input),
        }, { input: chunk.input });
      } else if (chunk.type === "tool-result") {
        logStructuredEvent("llm.tool.result", {
          callId,
          requestId,
          chatId,
          toolCallId: chunk.toolCallId,
          toolName: chunk.toolName,
          output: includeRawContent
            ? chunk.output
            : summarizeValue(chunk.output),
        }, { output: chunk.output });
      } else if (chunk.type === "tool-error") {
        logStructuredEvent("llm.tool.error", {
          callId,
          requestId,
          chatId,
          toolCallId: chunk.toolCallId,
          toolName: chunk.toolName,
          errorType: typeof chunk.error,
        });
      }

      await onChunk?.({ chunk });
    },
    onStepEnd: async (step) => {
      const interactions = step.toolCalls.map((toolCall) => {
        const result = step.toolResults.find(
          (toolResult) => toolResult.toolCallId === toolCall.toolCallId,
        );
        return {
          tool: toolCall.toolName,
          args: toolCall.input,
          result: result?.output,
          latencyMs: step.performance.toolExecutionMs[toolCall.toolCallId] ?? null,
        };
      });
      logStructuredEvent("agent.step.completed", {
        callId,
        requestId,
        chatId,
        provider: activeProvider,
        model: activeModel,
        step: step.stepNumber + 1,
        tools: includeRawContent
          ? interactions
          : interactions.map((interaction) => ({
              tool: interaction.tool,
              args: summarizeValue(interaction.args),
              result:
                interaction.result === undefined
                  ? null
                  : summarizeValue(interaction.result),
              latencyMs: interaction.latencyMs,
            })),
        latencyMs: step.performance.stepTimeMs,
        inputTokens: step.usage.inputTokens ?? null,
        outputTokens: step.usage.outputTokens ?? null,
        estimatedCostUsd: estimateLlmCost(
          activeProvider,
          activeModel,
          step.usage.inputTokens,
          step.usage.outputTokens,
        ),
        totalTokens:
          (step.usage.inputTokens ?? 0) + (step.usage.outputTokens ?? 0),
      }, { tools: interactions });
      await onStepEnd?.(step);
    },
    onFinish: async (result) => {
      logStructuredEvent("llm.response.completed", {
        callId,
        requestId,
        chatId,
        modelPurpose,
        provider: activeProvider,
        model: activeModel,
        latencyMs: Date.now() - startedAt,
        timeToFirstTokenMs,
        answerStreamMs: modelPurpose === "answer"
          ? Math.max(0, Date.now() - startedAt)
          : null,
        finishReason: result.finishReason,
        inputTokens: result.usage.inputTokens,
        outputTokens: result.usage.outputTokens,
        responseCharacters: result.text.length,
        ...(includeRawContent ? { response: result.text } : {}),
      }, { response: result.text, streamedResponse: partialResponse, partialResponseTruncated });
      await onFinish?.(result);
    },
    onAbort: async (result) => {
      logStructuredEvent("llm.response.aborted", {
        callId,
        requestId,
        chatId,
        modelPurpose,
        provider: activeProvider,
        model: activeModel,
        latencyMs: Date.now() - startedAt,
        timeToFirstTokenMs,
        answerStreamMs: modelPurpose === "answer"
          ? Math.max(0, Date.now() - startedAt)
          : null,
        completedSteps: result.steps.length,
      }, { partialResponse, partialResponseTruncated });
      await onAbort?.(result);
    },
    onError: async (result) => {
      logStructuredEvent("llm.response.failed", {
        callId,
        requestId,
        chatId,
        modelPurpose,
        provider: activeProvider,
        model: activeModel,
        latencyMs: Date.now() - startedAt,
        timeToFirstTokenMs,
        answerStreamMs: modelPurpose === "answer"
          ? Math.max(0, Date.now() - startedAt)
          : null,
        errorType:
          result.error instanceof Error
            ? result.error.name
            : typeof result.error,
        errorMessage:
          result.error instanceof Error ? result.error.message : undefined,
        ...getProviderErrorDetails(result.error),
        ...getStepDiagnostics?.(),
      }, { partialResponse, partialResponseTruncated });
      await onError?.(result);
    },
  });
}