import { logStructuredEvent } from "@/lib/llm";
import { getChatTestOverrides } from "@/lib/chat-test-context";
import {
  buildDocumentAnswerPrompt,
} from "./answer";
import {
  planQuestionForRetrieval,
  type QuestionIntent,
} from "./experimental";
import {
  DOCUMENT_RELEVANCE_THRESHOLD,
  evaluateGroundedSubQueries,
} from "./grounding";
import {
  retrieveDocumentChunksWithTrace,
} from "./retrieve";
import type {
  RetrievalTrace,
  RetrievalTraceCandidate,
} from "./retrieval-trace";
import { deriveStageElapsedMs } from "@/lib/request-traces";

function mergeTraceCandidates(
  candidates: RetrievalTraceCandidate[][],
  scoreKey: "similarity" | "keywordScore" | "rrfScore",
) {
  const merged = new Map<string, RetrievalTraceCandidate>();
  for (const candidate of candidates.flat()) {
    const current = merged.get(candidate.chunkId);
    const nextScore = candidate[scoreKey] ?? Number.NEGATIVE_INFINITY;
    const currentScore = current?.[scoreKey] ?? Number.NEGATIVE_INFINITY;
    if (!current || nextScore > currentScore) {
      merged.set(candidate.chunkId, {
        ...candidate,
        rank: current ? Math.min(current.rank, candidate.rank) : candidate.rank,
      });
    } else {
      current.rank = Math.min(current.rank, candidate.rank);
    }
  }

  return [...merged.values()]
    .sort((left, right) => {
      const scoreDifference =
        (right[scoreKey] ?? Number.NEGATIVE_INFINITY) -
        (left[scoreKey] ?? Number.NEGATIVE_INFINITY);
      return scoreDifference || left.rank - right.rank;
    })
    .map((candidate, index) => ({ ...candidate, rank: index + 1 }));
}

export async function retrieveGroundedQuestionWithTrace(input: {
  userId: string;
  query: string;
  topK: number;
  requestId: string;
  chatId?: string;
  intent?: QuestionIntent;
  signal?: AbortSignal;
  planningStartedAtMs?: number;
}) {
  const planningStartedAtMs = input.planningStartedAtMs ?? Date.now();
  const plan = await planQuestionForRetrieval(input.query, {
    requestId: input.requestId,
    signal: input.signal,
  });
  if (plan.cleanedQuestion.length === 0 || plan.subQueries.length === 0) {
    throw new Error("The question is empty after cleanup.");
  }

  logStructuredEvent("rag.question.plan", {
    requestId: input.requestId,
    ...(input.chatId ? { chatId: input.chatId } : {}),
    originalQuestion: plan.originalQuestion,
    cleanedQuestion: plan.cleanedQuestion,
    intent: input.intent ?? "ambiguous",
    ruleMatched: plan.ruleMatched,
    ruleReasons: plan.ruleReasons,
    decompositionAttempted: plan.decompositionAttempted,
    decompositionOutput: plan.llmOutput,
    decomposed: plan.decomposed,
    fallback: plan.fallback,
    ...(plan.errorType ? { decompositionErrorType: plan.errorType } : {}),
    subQueries: plan.subQueries,
  }, {
    originalQuestion: plan.originalQuestion,
    cleanedQuestion: plan.cleanedQuestion,
    subQueries: plan.subQueries,
    decompositionOutput: plan.llmOutput,
  });
  logStructuredEvent("chat.planning.completed", {
    requestId: input.requestId,
    ...(input.chatId ? { chatId: input.chatId } : {}),
    latencyMs: deriveStageElapsedMs(planningStartedAtMs),
    intent: input.intent ?? "ambiguous",
    deferredForRetrieval: true,
    decompositionAttempted: plan.decompositionAttempted,
  });

  const retrievalResults = await Promise.all(
    plan.subQueries.map((query) =>
      (getChatTestOverrides()?.retrieve ?? retrieveDocumentChunksWithTrace)({
        userId: input.userId,
        query,
        topK: input.topK,
        requestId: input.requestId,
        chatId: input.chatId,
        signal: input.signal,
        ...(plan.decompositionAttempted ? { rewrite: false } : {}),
      }),
    ),
  );

  const evaluation = evaluateGroundedSubQueries(
    retrievalResults.map((retrieval, index) => ({
      query: plan.subQueries[index] ?? "",
      candidates: retrieval.chunks,
    })),
    input.topK,
  );
  const { chunks, coveredSubQueries, uncoveredSubQueries } = evaluation;
  const answerPrompt = buildDocumentAnswerPrompt(chunks, {
    coveredSubQueries,
    uncoveredSubQueries,
  });
  const traces = retrievalResults.map(({ trace }) => trace);
  const firstTrace = traces[0];
  if (!firstTrace) {
    throw new Error("Retrieval did not produce a trace.");
  }

  const trace: RetrievalTrace = {
    answerModelCalled: false,
    query: {
      original: input.query,
      search: plan.subQueries.join(" | "),
      rewritten:
        plan.cleanedQuestion !== input.query ||
        plan.decompositionAttempted ||
        traces.some((queryTrace) => queryTrace.query.rewritten),
    },
    method: firstTrace.method,
    vectorCandidates: mergeTraceCandidates(
      traces.map((queryTrace) => queryTrace.vectorCandidates),
      "similarity",
    ),
    keywordCandidates: mergeTraceCandidates(
      traces.map((queryTrace) => queryTrace.keywordCandidates),
      "keywordScore",
    ),
    fusedCandidates: mergeTraceCandidates(
      traces.map((queryTrace) => queryTrace.fusedCandidates),
      "rrfScore",
    ),
    promptChunks: answerPrompt.sources.map((source) => ({
      label: `[${source.id}]`,
      chunkId: source.chunkId,
      sourceFile: source.sourceFile,
      pageNumber: source.pageNumber,
      sectionTitle: source.sectionTitle,
    })),
    promptContext: answerPrompt.context,
  };

  logStructuredEvent("rag.question.retrieval", {
    requestId: input.requestId,
    ...(input.chatId ? { chatId: input.chatId } : {}),
    originalQuestion: plan.originalQuestion,
    intent: input.intent ?? "ambiguous",
    relevanceThreshold: DOCUMENT_RELEVANCE_THRESHOLD,
    subQueries: evaluation.diagnostics,
    coveredSubQueries,
    uncoveredSubQueries,
    mergedChunkIds: chunks.map((chunk) => chunk.chunk_id),
  });

  return {
    originalQuestion: plan.originalQuestion,
    cleanedQuestion: plan.cleanedQuestion,
    subQueries: plan.subQueries,
    decompositionAttempted: plan.decompositionAttempted,
    decomposed: plan.decomposed,
    fallback: plan.fallback,
    chunks,
    coveredSubQueries,
    uncoveredSubQueries,
    subQueryDiagnostics: evaluation.diagnostics,
    answerPrompt,
    trace,
  };
}
