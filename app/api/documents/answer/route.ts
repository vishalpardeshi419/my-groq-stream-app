import { randomUUID } from "node:crypto";
import { z } from "zod";
import { auth } from "@/lib/auth";
import { withRequestTrace } from "@/lib/request-traces";
import { logStructuredEvent } from "@/lib/llm";
import {
  NO_DOCUMENT_ANSWER,
} from "@/lib/rag/answer";
import { generateCitedDocumentAnswer } from "@/lib/rag/answer-generation";
import { cleanQuestionForRetrieval } from "@/lib/rag/experimental";
import { retrieveGroundedQuestionWithTrace } from "@/lib/rag/grounded-retrieval";
import type { RetrievalTrace } from "@/lib/rag/retrieval-trace";

const answerSchema = z.object({
  query: z.string().trim().min(1).max(1_000),
});

export async function POST(request: Request) {
  const startedAt = Date.now();
  let userId: string;
  try {
    const session = await auth.api.getSession({ headers: request.headers });
    if (!session) {
      return Response.json(
        { error: "Sign in to ask questions about your documents." },
        { status: 401 },
      );
    }
    userId = session.user.id;
  } catch (error) {
    console.error(
      JSON.stringify({
        event: "rag.answer.authentication.failed",
        errorType: error instanceof Error ? error.name : typeof error,
      }),
    );
    return Response.json(
      { error: "Unable to verify your current session." },
      { status: 500 },
    );
  }

  const contentLength = Number(request.headers.get("content-length"));
  if (Number.isFinite(contentLength) && contentLength > 16 * 1024) {
    return Response.json(
      { error: "Question requests must be 16 KB or smaller." },
      { status: 413 },
    );
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Request body must be valid JSON." }, { status: 400 });
  }

  const parsed = answerSchema.safeParse(body);
  if (!parsed.success) {
    return Response.json(
      { error: "Provide a question of up to 1,000 characters." },
      { status: 400 },
    );
  }
  if (!cleanQuestionForRetrieval(parsed.data.query)) {
    return Response.json(
      { error: "Provide a non-empty document question." },
      { status: 400 },
    );
  }

  return withRequestTrace("", userId, async () => {
  const requestId = randomUUID();
  let retrievalTrace: RetrievalTrace | undefined;
  let answerModelCalled = false;
  try {
    const retrieval = await retrieveGroundedQuestionWithTrace({
      userId,
      query: parsed.data.query,
      topK: 5,
      requestId,
      signal: request.signal,
    });
    retrievalTrace = retrieval.trace;

    if (retrieval.chunks.length === 0) {
      logStructuredEvent("rag.answer.completed", {
        requestId,
        originalQuestion: parsed.data.query,
        cleanedQuestion: retrieval.cleanedQuestion,
        intent: "document",
        selectedMode: "not-in-document",
        answerModelCalled: false,
        citationCount: 0,
        status: "completed",
        latencyMs: Date.now() - startedAt,
      });
      return Response.json({
        answer: NO_DOCUMENT_ANSWER,
        citations: [],
        answerPath: "not-in-document",
        sourceLabel: "No document source used.",
        queryDiagnostics: {
          cleanedQuestion: retrieval.cleanedQuestion,
          decompositionAttempted: retrieval.decompositionAttempted,
          decomposed: retrieval.decomposed,
          fallback: retrieval.fallback,
          subQueries: retrieval.subQueries,
          subQueryResults: retrieval.subQueryDiagnostics,
        },
        retrievalTrace: { ...retrieval.trace, answerModelCalled: false },
      });
    }

    answerModelCalled = true;
    const generated = await generateCitedDocumentAnswer({
      question: retrieval.cleanedQuestion,
      chunks: retrieval.chunks,
      requestId,
      signal: request.signal,
      coveredSubQueries: retrieval.coveredSubQueries,
      uncoveredSubQueries: retrieval.uncoveredSubQueries,
    });

    logStructuredEvent("rag.answer.completed", {
      requestId,
      originalQuestion: parsed.data.query,
      cleanedQuestion: retrieval.cleanedQuestion,
      intent: "document",
      selectedMode:
        generated.citations.length > 0 ? "document" : "not-in-document",
      answerModelCalled,
      citationCount: generated.citations.length,
      status: "completed",
      latencyMs: Date.now() - startedAt,
    });
    return Response.json({
      ...generated,
      answerPath:
        generated.citations.length > 0 ? "document" : "not-in-document",
      queryDiagnostics: {
        cleanedQuestion: retrieval.cleanedQuestion,
        decompositionAttempted: retrieval.decompositionAttempted,
        decomposed: retrieval.decomposed,
        fallback: retrieval.fallback,
        subQueries: retrieval.subQueries,
        subQueryResults: retrieval.subQueryDiagnostics,
      },
      retrievalTrace: {
        ...retrieval.trace,
        answerModelCalled: generated.retriedForCitations || generated.citations.length > 0,
      },
    });
  } catch (error) {
    logStructuredEvent("rag.answer.failed", {
      requestId,
      originalQuestion: parsed.data.query,
      cleanedQuestion: cleanQuestionForRetrieval(parsed.data.query),
      selectedMode: "error",
      status: "failed",
      latencyMs: Date.now() - startedAt,
      userId,
      errorType: error instanceof Error ? error.name : typeof error,
      errorMessage: error instanceof Error ? error.message : String(error),
      retrievalCompleted: retrievalTrace !== undefined,
      answerModelCalled,
    });
    return Response.json(
      {
        error: "Unable to answer from your documents. Check server logs and retry.",
        requestId,
        ...(retrievalTrace ? { retrievalTrace } : {}),
      },
      { status: 503 },
    );
  }
  });
}
