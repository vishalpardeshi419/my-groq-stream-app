import type { QuestionIntent } from "./experimental";

export const DOCUMENT_RELEVANCE_THRESHOLD = 0.55;

export type GroundedRankedChunk = {
  chunk_id: string;
  hybrid_score?: number;
  similarity: number;
};

export type GroundedSearchChunk = GroundedRankedChunk & {
  page_number: number | null;
  content?: string;
};

const COVERAGE_STOP_WORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "can", "describe",
  "difference", "differences", "do", "does", "explain", "for", "from",
  "how", "is", "it", "its", "me", "of", "one", "please", "simple",
  "tell", "the", "to", "what", "when", "where", "which", "with", "work",
  "works", "basics", "example", "examples", "topic", "topics",
  "statement", "keyword",
]);

function normalizeCoverageText(value: string) {
  return value
    .toLowerCase()
    .replace(/[^\p{L}\p{N}_+\-*/=<>!&|]+/gu, " ");
}

function extractCoverageAnchors(query: string) {
  const text = normalizeCoverageText(query);
  const words = text
    .match(/[\p{L}\p{N}_][\p{L}\p{N}_+-]*/gu)
    ?.map((word) => word.replace(/^[+\-]+|[+\-]+$/g, ""))
    .filter((word) =>
      word.length >= 3 &&
      !COVERAGE_STOP_WORDS.has(word),
    ) ?? [];
  const operators = text.match(/===|==|!=|=>|&&|\|\|/gu) ?? [];
  return [...new Set([...words, ...operators])];
}

function contextContainsAnchor(context: string, anchor: string) {
  if (context.includes(anchor)) return true;
  if (anchor.endsWith("s") && anchor.length > 3) {
    return context.includes(anchor.slice(0, -1));
  }
  if (anchor.length > 3) {
    return context.includes(`${anchor}s`);
  }
  return false;
}

export function hasSufficientDocumentEvidence(
  query: string,
  candidates: GroundedSearchChunk[],
) {
  if (candidates.length === 0) return false;
  const context = normalizeCoverageText(
    candidates
      .map((candidate) => candidate.content ?? "")
      .join("\n"),
  );
  if (!context.trim()) return false;

  const anchors = extractCoverageAnchors(query);
  if (anchors.length === 0) return false;

  const supportedAnchors = anchors.filter((anchor) =>
    contextContainsAnchor(context, anchor),
  );
  if (supportedAnchors.length === 0) return false;

  // At least one highly distinctive query anchor must be represented. Generic
  // words are excluded, so JavaScript basics and Python remain distinguishable
  // without adding a new similarity threshold.
  const distinctiveAnchors = anchors.filter((anchor) =>
    /^[^a-z]$/i.test(anchor) ||
    anchor.length >= 4 ||
    /^(===|==|!=|=>|&&|\|\|)$/.test(anchor),
  );
  return distinctiveAnchors.length === 0 ||
    distinctiveAnchors.some((anchor) =>
      contextContainsAnchor(context, anchor),
    );
}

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
    const evidenceCandidates = relevantCandidates.filter((candidate) =>
      typeof candidate.content === "string",
    );
    const passedEvidence =
      evidenceCandidates.length > 0
        ? hasSufficientDocumentEvidence(query, evidenceCandidates)
        : relevantCandidates.length > 0;
    return {
      query,
      relevantCandidates: passedEvidence ? relevantCandidates : [],
      diagnostic: {
        query,
        passedThreshold: passedEvidence,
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
