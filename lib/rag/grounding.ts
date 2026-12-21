import type { QuestionIntent } from "./experimental";

export const DOCUMENT_RELEVANCE_THRESHOLD = 0.55;

export type GroundedRankedChunk = {
  chunk_id: string;
  hybrid_score?: number;
  similarity: number;
};

export type GroundedSearchChunk = GroundedRankedChunk & {
  page_number: number | null;
};

export type GroundedSubQueryResult<T extends GroundedSearchChunk> = {
  query: string;
  candidates: T[];
};

export type GroundedSubQueryEvaluation<T extends GroundedSearchChunk> = {
  chunks: T[];
  coveredSubQueries: string[];
  uncoveredSubQueries: string[];
  diagnostics: Array<{
    query: string;
    passedThreshold: boolean;
    candidateCount: number;
    topCandidates: Array<{
      rank: number;
      chunkId: string;
      pageNumber: number | null;
      similarity: number;
      rrfScore: number;
    }>;
  }>;
};

export function isDocumentRelevant(similarity: number) {
  return similarity >= DOCUMENT_RELEVANCE_THRESHOLD;
}

export function shouldVerifyDocumentCitations(coveredSubQueryCount: number) {
  return coveredSubQueryCount > 0;
}

/**
 * Determines the answer path based on user intent and retrieval coverage.
 *
 * Routing rules:
 * - If the intent is "general" or "tool", use the non-RAG assistant path.
 * - Otherwise, any sub-query that passes the relevance threshold uses documents.
 * - If the intent is "document" or "ambiguous" and no sub-query passes,
 *   return "not-in-document" (explicit abstention). Retrieval failure must
 *   not be treated as proof the user wanted a general answer.
 * - The generalMode checkbox only enables fallback for ambiguous questions;
 *   it never overrides a "document" intent.
 */
export function determineAnswerPath(
  coveredSubQueryCount: number,
  intent: QuestionIntent,
  generalModeEnabled: boolean,
): "document" | "general" | "not-in-document" {
  if (intent === "general" || intent === "tool") return "general";
  if (coveredSubQueryCount > 0) return "document";
  if (intent === "ambiguous" && generalModeEnabled) return "general";
  return "not-in-document";
}

export function shouldUseGeneralFallback(
  intent: QuestionIntent,
  generalModeEnabled: boolean,
  validCitationCount: number,
) {
  // General fallback is only valid when the user explicitly opted into it
  // (generalMode) and the intent is not a hard "document" request.
  if (intent === "document") return false;
  return generalModeEnabled && validCitationCount === 0;
}

function compareChunkScores<T extends GroundedRankedChunk>(
  left: T,
  right: T,
) {
  return (
    (right.hybrid_score ?? 0) - (left.hybrid_score ?? 0) ||
    right.similarity - left.similarity ||
    left.chunk_id.localeCompare(right.chunk_id)
  );
}

export function mergeGroundedChunks<T extends GroundedRankedChunk>(
  passingGroups: T[][],
  topK: number,
) {
  const bestByChunkId = new Map<string, T>();
  for (const group of passingGroups) {
    for (const chunk of group) {
      const current = bestByChunkId.get(chunk.chunk_id);
      if (!current || compareChunkScores(chunk, current) < 0) {
        bestByChunkId.set(chunk.chunk_id, chunk);
      }
    }
  }

  const rankedChunks = [...bestByChunkId.values()].sort(compareChunkScores);
  const selected = new Map<string, T>();
  for (const group of passingGroups) {
    const bestForSubQuery = [...group].sort(compareChunkScores)[0];
    if (bestForSubQuery) selected.set(bestForSubQuery.chunk_id, bestForSubQuery);
  }
  for (const chunk of rankedChunks) {
    if (selected.size >= topK) break;
    selected.set(chunk.chunk_id, chunk);
  }

  return [...selected.values()].sort(compareChunkScores).slice(0, topK);
}

export function evaluateGroundedSubQueries<T extends GroundedSearchChunk>(
  results: GroundedSubQueryResult<T>[],
  topK: number,
): GroundedSubQueryEvaluation<T> {
  const evaluated = results.map(({ query, candidates }) => {
    const relevantCandidates = candidates.filter((candidate) =>
      isDocumentRelevant(candidate.similarity),
    );
    return {
      query,
      relevantCandidates,
      diagnostic: {
        query,
        passedThreshold: relevantCandidates.length > 0,
        candidateCount: candidates.length,
        topCandidates: candidates.slice(0, 3).map((candidate, index) => ({
          rank: index + 1,
          chunkId: candidate.chunk_id,
          pageNumber: candidate.page_number,
          similarity: candidate.similarity,
          rrfScore: candidate.hybrid_score ?? 0,
        })),
      },
    };
  });
  const coveredSubQueries = evaluated
    .filter(({ diagnostic }) => diagnostic.passedThreshold)
    .map(({ query }) => query);
  const uncoveredSubQueries = evaluated
    .filter(({ diagnostic }) => !diagnostic.passedThreshold)
    .map(({ query }) => query);

  return {
    chunks: mergeGroundedChunks(
      evaluated.map(({ relevantCandidates }) => relevantCandidates),
      topK,
    ),
    coveredSubQueries,
    uncoveredSubQueries,
    diagnostics: evaluated.map(({ diagnostic }) => diagnostic),
  };
}
