import { AsyncLocalStorage } from "node:async_hooks";
import { getDatabasePool } from "@/lib/database";
import type { RuntimeLogEntry } from "@/lib/runtime-logs";

type Outcome =
  | "answered"
  | "partial"
  | "not-covered"
  | "service-error"
  | "rate-limited"
  | "timed-out";

type RequestTrace = {
  requestId: string;
  userId: string;
  question: string;
  intent: string | null;
  answerPath: string | null;
  subQueries: string[];
  chunks: Array<{ chunkId: string; pageNumber: number | null; score: number | null }>;
  toolCalls: Array<{
    callId: string;
    name: string;
    durationMs: number | null;
    elapsedMs: number | null;
    attemptCount: number;
    retries: number;
    status: "started" | "completed" | "failed" | "timeout" | "compacted";
  }>;
  planningModelMs: number | null;
  retrievalModelMs: number | null;
  answerModelMs: number | null;
  embeddingMs: number | null;
  vectorSearchMs: number | null;
  keywordSearchMs: number | null;
  rrfMs: number | null;
  rerankingMs: number | null;
  timeToFirstTokenMs: number | null;
  answerStreamMs: number | null;
  stageMetrics: Record<string, { state: "measured" | "skipped" | "unknown"; ms: number | null }>;
  inputTokens: number | null;
  outputTokens: number | null;
  planningLatencyMs: number | null;
  retrievalLatencyMs: number | null;
  modelLatencyMs: number | null;
  estimatedCostUsd: number | null;
  startedAt: number;
  events: RuntimeLogEntry[];
};

const storage = new AsyncLocalStorage<RequestTrace>();

function numberValue(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function deriveStageElapsedMs(startedAt: number, finishedAt = Date.now()) {
  return Math.max(0, finishedAt - startedAt);
}

export function measurementState(
  state: unknown,
  ms: number | null,
): { state: "measured" | "skipped" | "unknown"; ms: number | null } {
  if (state === "skipped") return { state: "skipped", ms: null };
  if (state === "measured") {
    return ms === null
      ? { state: "unknown", ms: null }
      : { state: "measured", ms };
  }
  return { state: "unknown", ms: null };
}

export function shouldRetrievalStageBeSkipped(input: {
  retrievalMs: number | null;
  embeddingState?: "measured" | "skipped" | "unknown";
  vectorSearchState?: "measured" | "skipped" | "unknown";
  keywordSearchState?: "measured" | "skipped" | "unknown";
}) {
  return input.retrievalMs === null &&
    input.embeddingState !== "measured" &&
    input.vectorSearchState !== "measured" &&
    input.keywordSearchState !== "measured";
}

function updateFromEvent(trace: RequestTrace, entry: RuntimeLogEntry) {
  if (entry.event === "chat.planning.started") {
    trace.stageMetrics.planning = { state: "unknown", ms: null };
  }
  if (entry.event === "chat.planning.completed") {
    const ms = numberValue(entry.latencyMs);
    trace.planningLatencyMs = ms;
    trace.stageMetrics.planning = ms === null
      ? { state: "unknown", ms: null }
      : { state: "measured", ms };
  }
  if (entry.event === "chat.retrieval.skipped") {
    if (!shouldRetrievalStageBeSkipped({
      retrievalMs: trace.retrievalLatencyMs,
      embeddingState: trace.stageMetrics.embedding?.state,
      vectorSearchState: trace.stageMetrics.vectorSearch?.state,
      keywordSearchState: trace.stageMetrics.keywordSearch?.state,
    })) return;
    trace.retrievalLatencyMs = null;
    trace.stageMetrics.retrieval = { state: "skipped", ms: null };
    trace.stageMetrics.embedding = { state: "skipped", ms: null };
    trace.stageMetrics.vectorSearch = { state: "skipped", ms: null };
    trace.stageMetrics.keywordSearch = { state: "skipped", ms: null };
    trace.stageMetrics.rrf = { state: "skipped", ms: null };
    trace.stageMetrics.reranking = { state: "skipped", ms: null };
  }
  if (typeof entry.originalQuestion === "string" && entry.originalQuestion.trim()) {
    trace.question = entry.originalQuestion;
  }
  if (typeof entry.intent === "string") trace.intent = entry.intent;
  if (typeof entry.selectedMode === "string") trace.answerPath = entry.selectedMode;
  if (typeof entry.answerPath === "string") trace.answerPath = entry.answerPath;

  if (Array.isArray(entry.subQueries)) {
    const subQueries = entry.subQueries.filter(
      (value): value is string => typeof value === "string",
    );
    if (subQueries.length > 0) trace.subQueries = subQueries;
  }

  if (entry.event === "rag.retrieval.completed") {
    const promptChunks = Array.isArray(entry.promptChunks) ? entry.promptChunks : [];
    const fused = Array.isArray(entry.fusedCandidates) ? entry.fusedCandidates : [];
    const vector = Array.isArray(entry.vectorCandidates) ? entry.vectorCandidates : [];
    const scores = new Map<string, number | null>();
    for (const candidate of [...fused, ...vector]) {
      if (!candidate || typeof candidate !== "object") continue;
      const row = candidate as Record<string, unknown>;
      if (typeof row.chunkId !== "string") continue;
      const score = numberValue(row.rrfScore) ??
        numberValue(row.similarity) ??
        numberValue(row.keywordScore);
      scores.set(row.chunkId, score);
    }
    trace.chunks = promptChunks
      .filter((candidate): candidate is Record<string, unknown> =>
        Boolean(candidate && typeof candidate === "object"))
      .map((candidate) => ({
        chunkId: String(candidate.chunkId ?? ""),
        pageNumber: numberValue(candidate.pageNumber),
        score: numberValue(candidate.rrfScore) ??
          numberValue(candidate.score) ??
          scores.get(String(candidate.chunkId ?? "")) ?? null,
      }))
      .filter((chunk) => chunk.chunkId.length > 0);
    trace.retrievalLatencyMs =
      numberValue(entry.latencyMs) ?? trace.retrievalLatencyMs;
    const retrievalMs = numberValue(entry.latencyMs);
    if (retrievalMs !== null) {
      trace.stageMetrics.retrieval = { state: "measured", ms: retrievalMs };
    }
    const timings = entry.timings && typeof entry.timings === "object"
      ? entry.timings as Record<string, unknown>
      : undefined;
    if (timings) {
      trace.embeddingMs = numberValue(timings.embeddingMs);
      trace.vectorSearchMs = numberValue(timings.vectorSearchMs);
      trace.keywordSearchMs = numberValue(timings.keywordSearchMs);
      trace.rrfMs = numberValue(timings.rrfMs);
      trace.rerankingMs = numberValue(timings.rerankingMs);
      trace.stageMetrics.embedding = measurementState(
        timings.embeddingState,
        trace.embeddingMs,
      );
      trace.stageMetrics.vectorSearch = measurementState(
        timings.vectorSearchMs === null ? "unknown" : "measured",
        trace.vectorSearchMs,
      );
      trace.stageMetrics.keywordSearch = measurementState(
        typeof timings.keywordSearchState === "string"
          ? timings.keywordSearchState
          : timings.keywordSearchMs === null ? "skipped" : "measured",
        trace.keywordSearchMs,
      );
      trace.stageMetrics.rrf = measurementState(
        typeof timings.rrfState === "string"
          ? timings.rrfState
          : timings.rrfMs === null ? "skipped" : "measured",
        trace.rrfMs,
      );
      trace.stageMetrics.reranking = measurementState(
        timings.rerankingState,
        trace.rerankingMs,
      );
    }
  }
  if (entry.event === "chat.rag.retrieval.completed" ||
      entry.event === "chat.rag.retrieval.failed") {
    const ms = numberValue(entry.latencyMs);
    trace.retrievalLatencyMs = ms ?? trace.retrievalLatencyMs;
    trace.stageMetrics.retrieval = ms === null
      ? { state: "unknown", ms: null }
      : { state: "measured", ms };
    if (entry.event === "chat.rag.retrieval.completed" &&
        Array.isArray(entry.retrievedChunks)) {
      trace.chunks = entry.retrievedChunks
        .filter((candidate): candidate is Record<string, unknown> =>
          Boolean(candidate && typeof candidate === "object"))
        .map((candidate) => ({
          chunkId: String(candidate.chunkId ?? ""),
          pageNumber: numberValue(candidate.pageNumber),
          score: numberValue(candidate.score),
        }))
        .filter((chunk) => chunk.chunkId.length > 0);
    }
  }

  if (entry.event === "llm.tool.call" &&
      typeof entry.toolName === "string") {
    const callId = typeof entry.toolCallId === "string"
      ? entry.toolCallId
      : typeof entry.callId === "string" ? entry.callId : "";
    if (callId && !trace.toolCalls.some((tool) => tool.callId === callId)) {
      trace.toolCalls.push({
        callId,
        name: entry.toolName,
        durationMs: null,
        elapsedMs: null,
        attemptCount: 0,
        retries: 0,
        status: "started",
      });
    }
  }
  if (typeof entry.event === "string" &&
      entry.event.startsWith("agent.tool.") &&
      typeof entry.toolName === "string") {
    const callId = typeof entry.toolCallId === "string" ? entry.toolCallId : "";
    if (!callId) return;
    const tool = trace.toolCalls.find((candidate) => candidate.callId === callId);
    if (!tool) {
      trace.toolCalls.push({
        callId,
        name: entry.toolName,
        durationMs: null,
        elapsedMs: null,
        attemptCount: numberValue(entry.attempt) ?? 0,
        retries: numberValue(entry.retries) ?? 0,
        status: "started",
      });
    }
    const target = trace.toolCalls.find((candidate) => candidate.callId === callId);
    if (!target) return;
    target.attemptCount = numberValue(entry.attempt) ?? target.attemptCount;
    target.retries = numberValue(entry.retries) ?? target.retries;
    target.elapsedMs = numberValue(entry.elapsedMs) ?? target.elapsedMs;
    if (entry.type === "started") target.status = "started";
    if (entry.type === "retry") target.status = "started";
    if (entry.type === "completed") {
      target.status = "completed";
      target.durationMs = numberValue(entry.durationMs);
    }
    if (entry.type === "failed") {
      target.status = "failed";
      target.durationMs = numberValue(entry.durationMs);
    }
    if (entry.type === "timeout") {
      target.status = "timeout";
      target.durationMs = numberValue(entry.durationMs);
    }
    if (entry.type === "compacted") {
      target.status = "compacted";
      target.durationMs = numberValue(entry.durationMs) ?? target.durationMs;
    }
  }
  if (entry.event === "llm.request.metrics") {
    trace.inputTokens = numberValue(entry.inputTokens);
    trace.outputTokens = numberValue(entry.outputTokens);
  }
  if (entry.event === "llm.time_to_first_token") {
    const ms = numberValue(entry.timeToFirstTokenMs);
    if (entry.modelPurpose === "answer") {
      if (trace.timeToFirstTokenMs === null ||
          (ms !== null && ms < trace.timeToFirstTokenMs)) {
        trace.timeToFirstTokenMs = ms;
      }
    }
  }
  if (entry.event === "llm.response.completed" ||
      entry.event === "llm.response.failed" ||
      entry.event === "llm.response.aborted") {
    const ms = numberValue(entry.latencyMs);
    const purpose = entry.modelPurpose;
    if (ms !== null) {
      if (purpose === "planning") {
        trace.planningModelMs = (trace.planningModelMs ?? 0) + ms;
      } else if (purpose === "retrieval") {
        trace.retrievalModelMs = (trace.retrievalModelMs ?? 0) + ms;
      } else if (purpose === "answer") {
        trace.answerModelMs = (trace.answerModelMs ?? 0) + ms;
      }
    }
    if (purpose === "answer") {
      const answerStreamMs = numberValue(entry.answerStreamMs);
      if (answerStreamMs !== null) {
        trace.answerStreamMs =
          (trace.answerStreamMs ?? 0) + answerStreamMs;
      }
      const ttft = numberValue(entry.timeToFirstTokenMs);
      if (ttft !== null &&
          (trace.timeToFirstTokenMs === null ||
            ttft < trace.timeToFirstTokenMs)) {
        trace.timeToFirstTokenMs = ttft;
      }
    }
  }
  if (entry.event === "llm.response.completed") {
    trace.inputTokens = numberValue(entry.inputTokens) ?? trace.inputTokens;
    trace.outputTokens = numberValue(entry.outputTokens) ?? trace.outputTokens;
  }
  if (entry.event === "agent.step.completed") {
    const cost = numberValue(entry.estimatedCostUsd);
    if (cost !== null) {
      trace.estimatedCostUsd =
        (trace.estimatedCostUsd ?? 0) + cost;
    }
  }
}

export function recordRequestTraceEvent(entry: RuntimeLogEntry) {
  const trace = storage.getStore();
  if (trace) {
    trace.events.push(entry);
    if (typeof entry.requestId === "string" && entry.requestId.trim()) {
      trace.requestId = entry.requestId;
    }
    updateFromEvent(trace, entry);
  }
}

function deriveOutcome(trace: RequestTrace): Outcome {
  const failed = trace.events.some((entry) =>
    entry.event === "llm.response.failed" ||
    entry.event === "chat.generation.error" ||
    entry.event === "chat.rag.retrieval.failed" ||
    entry.event === "rag.answer.failed");
  const timedOut = trace.events.some((entry) =>
    entry.event === "llm.response.aborted" ||
    entry.event === "agent.run.wall_clock_exceeded" ||
    entry.event === "agent.run.timeout" ||
    (typeof entry.status === "string" && entry.status.toLowerCase().includes("timed")) ||
    (typeof entry.reason === "string" && entry.reason.toLowerCase().includes("timeout")));
  if (timedOut) return "timed-out";

  const rateLimited = trace.events.some((entry) =>
    entry.event === "llm.provider.exhausted" ||
    entry.event === "llm.response.failed" &&
      (entry.providerErrorCategory === "rate-limit" ||
        entry.providerErrorStatusCode === 429));
  if (rateLimited) return "rate-limited";

  if (trace.events.some((entry) =>
    entry.event === "chat.rag.answer.not_covered" ||
    (entry.event === "chat.rag.answer.completed" &&
      (entry.answerPath === "not-in-document" || entry.selectedMode === "not-in-document")) ||
    (entry.event === "chat.question.completed" &&
      entry.answerPath === "not-in-document"))) {
    return "not-covered";
  }

  if (failed) return "service-error";

  const partial = trace.events.some((entry) =>
    entry.event === "llm.response.aborted" ||
    entry.event === "agent.run.step_limit_exceeded" ||
    entry.event === "agent.run.token_budget_exceeded" ||
    entry.event === "agent.run.wall_clock_exceeded" ||
    (entry.event === "chat.question.completed" && entry.status === "aborted"));
  if (partial) return "partial";

  return "answered";
}

function deriveLatency(trace: RequestTrace, now: number) {
  const retrievalEvent = trace.events.find((entry) => entry.event === "rag.retrieval.completed");
  const modelCompleted = trace.events.filter((entry) =>
    entry.event === "llm.response.completed");
  const modelFailed = trace.events.filter((entry) =>
    entry.event === "llm.response.failed" ||
    entry.event === "llm.response.aborted");

  const measuredRetrievalLatency =
    trace.retrievalLatencyMs ??
    numberValue(retrievalEvent?.latencyMs);
  const retrievalLatency = measuredRetrievalLatency ??
    null;
  const modelLatencies = [...modelCompleted, ...modelFailed]
    .map((entry) => numberValue(entry.latencyMs))
    .filter((value): value is number => value !== null);
  const modelLatency = modelLatencies.length > 0
    ? modelLatencies.reduce((sum, value) => sum + value, 0)
    : null;
  if (!trace.stageMetrics.planning) {
    trace.stageMetrics.planning = { state: "unknown", ms: null };
  }
  if (!trace.stageMetrics.retrieval) {
    trace.stageMetrics.retrieval = trace.retrievalLatencyMs === null
      ? { state: "unknown", ms: null }
      : { state: "measured", ms: trace.retrievalLatencyMs };
  }
  return {
    planningLatencyMs: trace.planningLatencyMs,
    retrievalLatencyMs: retrievalLatency,
    modelLatencyMs: modelLatency,
    totalLatencyMs: Math.max(0, now - trace.startedAt),
  };
}

export function estimateLlmCost(
  provider: string,
  model: string,
  inputTokens: number | undefined,
  outputTokens: number | undefined,
) {
  if (inputTokens === undefined || outputTokens === undefined) return null;
  const configured = process.env.TRACE_MODEL_PRICES;
  if (!configured) return null;
  try {
    const prices = JSON.parse(configured) as Record<string, unknown>;
    const rate = prices[`${provider}:${model}`];
    if (!rate || typeof rate !== "object") return null;
    const input = (rate as Record<string, unknown>).input;
    const output = (rate as Record<string, unknown>).output;
    if (typeof input !== "number" || typeof output !== "number") return null;
    return (inputTokens * input + outputTokens * output) / 1_000_000;
  } catch {
    return null;
  }
}

export async function withRequestTrace<T>(
  requestId: string,
  userId: string,
  operation: () => Promise<T>,
): Promise<T> {
  const trace: RequestTrace = {
    requestId,
    userId,
    question: "",
    intent: null,
    answerPath: null,
    subQueries: [],
    chunks: [],
    toolCalls: [],
    planningModelMs: null,
    retrievalModelMs: null,
    answerModelMs: null,
    embeddingMs: null,
    vectorSearchMs: null,
    keywordSearchMs: null,
    rrfMs: null,
    rerankingMs: null,
    timeToFirstTokenMs: null,
    answerStreamMs: null,
    stageMetrics: {},
    inputTokens: null,
    outputTokens: null,
    planningLatencyMs: null,
    retrievalLatencyMs: null,
    modelLatencyMs: null,
    estimatedCostUsd: null,
    startedAt: Date.now(),
    events: [],
  };

  let savePromise: Promise<void> | null = null;
  const save = () => {
    if (savePromise) return savePromise;
    savePromise = saveTraceNow();
    return savePromise;
  };
  const saveTraceNow = async () => {
    const now = Date.now();
    const latencies = deriveLatency(trace, now);
    const outcome = deriveOutcome(trace);
    try {
      await getDatabasePool().query(
        `INSERT INTO request_traces
          (request_id, user_id, question, intent, answer_path, sub_queries,
           chunks, tool_calls, input_tokens, output_tokens,
           total_latency_ms, planning_latency_ms, retrieval_latency_ms,
           model_latency_ms, outcome, estimated_cost_usd, started_at, finished_at,
           planning_model_ms, retrieval_model_ms, answer_model_ms,
           embedding_ms, vector_search_ms, keyword_search_ms, rrf_ms,
           reranking_ms, time_to_first_token_ms, answer_stream_ms, stage_metrics)
         VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8::jsonb,
                 $9, $10, $11, $12, $13, $14, $15, $16, $17, $18,
                 $19, $20, $21, $22, $23, $24, $25, $26, $27, $28, $29::jsonb)
         ON CONFLICT (request_id) DO UPDATE SET
           question = EXCLUDED.question,
           intent = EXCLUDED.intent,
           answer_path = EXCLUDED.answer_path,
           sub_queries = EXCLUDED.sub_queries,
           chunks = EXCLUDED.chunks,
           tool_calls = EXCLUDED.tool_calls,
           input_tokens = EXCLUDED.input_tokens,
           output_tokens = EXCLUDED.output_tokens,
           total_latency_ms = EXCLUDED.total_latency_ms,
           planning_latency_ms = EXCLUDED.planning_latency_ms,
           retrieval_latency_ms = EXCLUDED.retrieval_latency_ms,
           model_latency_ms = EXCLUDED.model_latency_ms,
           outcome = EXCLUDED.outcome,
           estimated_cost_usd = EXCLUDED.estimated_cost_usd,
           finished_at = EXCLUDED.finished_at,
           planning_model_ms = EXCLUDED.planning_model_ms,
           retrieval_model_ms = EXCLUDED.retrieval_model_ms,
           answer_model_ms = EXCLUDED.answer_model_ms,
           embedding_ms = EXCLUDED.embedding_ms,
           vector_search_ms = EXCLUDED.vector_search_ms,
           keyword_search_ms = EXCLUDED.keyword_search_ms,
           rrf_ms = EXCLUDED.rrf_ms,
           reranking_ms = EXCLUDED.reranking_ms,
           time_to_first_token_ms = EXCLUDED.time_to_first_token_ms,
           answer_stream_ms = EXCLUDED.answer_stream_ms,
           stage_metrics = EXCLUDED.stage_metrics`,
        [
          trace.requestId, trace.userId,
          trace.question || "Unknown question",
          trace.intent, trace.answerPath,
          JSON.stringify(trace.subQueries),
          JSON.stringify(trace.chunks),
          JSON.stringify(trace.toolCalls),
          trace.inputTokens, trace.outputTokens,
          latencies.totalLatencyMs, latencies.planningLatencyMs,
          latencies.retrievalLatencyMs, latencies.modelLatencyMs,
          outcome, trace.estimatedCostUsd,
          new Date(trace.startedAt), new Date(now),
          trace.planningModelMs,
          trace.retrievalModelMs,
          trace.answerModelMs,
          trace.embeddingMs,
          trace.vectorSearchMs,
          trace.keywordSearchMs,
          trace.rrfMs,
          trace.rerankingMs,
          trace.timeToFirstTokenMs,
          trace.answerStreamMs,
          JSON.stringify(trace.stageMetrics),
        ],
      );
    } catch (error) {
      console.error(JSON.stringify({
        event: "request_trace.persistence.failed",
        requestId: trace.requestId,
        errorType: error instanceof Error ? error.name : typeof error,
      }));
    }
  };

  return storage.run(trace, async () => {
    try {
      const result = await operation();
      if (result instanceof Response && result.body) {
        const reader = result.body.getReader();
        const body = new ReadableStream<Uint8Array>({
          async pull(controller) {
            try {
              const chunk = await reader.read();
              if (chunk.done) {
                await save();
                controller.close();
              } else {
                controller.enqueue(chunk.value);
              }
            } catch (error) {
              await save();
              controller.error(error);
            }
          },
          async cancel(reason) {
            await reader.cancel(reason);
            await save();
          },
        });
        return new Response(body, {
          status: result.status,
          statusText: result.statusText,
          headers: result.headers,
        }) as T;
      }
      await save();
      return result;
    } catch (error) {
      await save();
      throw error;
    }
  });
}
