import { RECIPROCAL_RANK_CONSTANT } from "./hybrid-search";
import type { AnswerCitation, buildDocumentAnswerPrompt } from "./answer";
import type {
  KeywordSearchDiagnosticCandidate,
  RagSearchChunk,
  RagSearchTrace,
} from "./search";

type EvaluationVariant = {
  name: string;
  chunkSize: number;
  strategy: "vector" | "hybrid";
  rewrite: boolean;
  rerank: boolean;
};

export function createEvaluationRetrievalTrace(input: {
  requestId: string;
  variant: EvaluationVariant;
  question: { id: string; question: string };
  searchQuery: string;
  topK: number;
  searchTrace: RagSearchTrace;
  promptChunks: RagSearchChunk[];
  prompt: ReturnType<typeof buildDocumentAnswerPrompt>;
}) {
  return {
    event: "rag.eval.retrieval.trace",
    requestId: input.requestId,
    variant: {
      name: input.variant.name,
      strategy: input.variant.strategy,
      chunkSizeTokens: input.variant.chunkSize,
      queryRewriteEnabled: input.variant.rewrite,
      rerankingEnabled: input.variant.rerank,
      topK: input.topK,
      candidateCount: input.variant.rerank ? 20 : input.topK,
    },
    question: {
      id: input.question.id,
      original: input.question.question,
      sentToAnswerModel: input.question.question,
    },
    query: {
      original: input.question.question,
      search: input.searchQuery,
      rewritten: input.variant.rewrite,
    },
    ranking: {
      vectorCandidates: input.searchTrace.vectorCandidates.map(
        ({ rank, chunk }) => ({
          rank,
          chunkId: chunk.chunk_id,
          sourceFile: chunk.source_file,
          pageNumber: chunk.page_number,
          sectionTitle: chunk.section_title,
          tokenCount: chunk.token_count,
          similarity: chunk.similarity,
        }),
      ),
      keywordCandidates: input.searchTrace.keywordCandidates.map(
        ({ rank, score, chunk }) => ({
          rank,
          chunkId: chunk.chunk_id,
          sourceFile: chunk.source_file,
          pageNumber: chunk.page_number,
          sectionTitle: chunk.section_title,
          tokenCount: chunk.token_count,
          keywordScore: score,
        }),
      ),
      fusion: input.variant.strategy === "hybrid"
        ? {
            method: "Reciprocal Rank Fusion",
            constant: RECIPROCAL_RANK_CONSTANT,
            candidates: input.searchTrace.fusedCandidates.map((chunk, index) => ({
              rank: index + 1,
              chunkId: chunk.chunk_id,
              sourceFile: chunk.source_file,
              pageNumber: chunk.page_number,
              sectionTitle: chunk.section_title,
              tokenCount: chunk.token_count,
              rrfScore: chunk.hybrid_score,
              vectorRank: chunk.vector_rank,
              keywordRank: chunk.keyword_rank,
            })),
          }
        : null,
    },
    prompt: {
      chunks: input.promptChunks.map((chunk, index) => ({
        rank: index + 1,
        label: `[${index + 1}]`,
        chunkId: chunk.chunk_id,
        sourceFile: chunk.source_file,
        pageNumber: chunk.page_number,
        sectionTitle: chunk.section_title,
        tokenCount: chunk.token_count,
        similarity: chunk.similarity,
      })),
      context: input.prompt.context,
      system: input.prompt.system,
    },
  };
}

export function createEvaluationCitationSourceMapping(input: {
  requestId: string;
  variantName: string;
  questionId: string;
  sources: AnswerCitation[];
}) {
  return {
    event: "rag.eval.citation.source_mapping",
    requestId: input.requestId,
    variant: input.variantName,
    questionId: input.questionId,
    mappings: input.sources.map((source, index) => ({
      label: `[${source.id}]`,
      chunkId: source.chunkId,
      sourceFile: source.sourceFile,
      pageNumber: source.pageNumber,
      sectionTitle: source.sectionTitle,
      retrievalRank: index + 1,
    })),
  };
}

export function createEvaluationKeywordSearchLog(input: {
  requestId: string;
  questionId: string;
  variantName: string;
  query: string;
  queryWasEmpty: boolean;
  candidates: KeywordSearchDiagnosticCandidate[];
}) {
  return {
    event: "rag.eval.keyword_search.completed",
    requestId: input.requestId,
    questionId: input.questionId,
    variant: input.variantName,
    query: input.query,
    queryWasEmpty: input.queryWasEmpty,
    candidateCount: input.candidates.length,
    noMatchReason: input.candidates.length === 0
      ? input.queryWasEmpty
        ? "empty-query"
        : "no-rows-matched-plainto_tsquery-and-search-filters"
      : null,
    textSearchConfiguration: "simple",
    queryConstruction: "plainto_tsquery('simple', query)",
    indexedColumn: "rag_chunks.search_vector",
    keywordIndex: "GIN on the temporary evaluation table",
    filters: [
      "documents.user_id matches the evaluation user",
      "documents.embedding_model matches the configured embedding model",
    ],
    rankingFunction: "ts_rank_cd",
    candidates: input.candidates,
  };
}

export function createEvaluationKeywordSearchErrorLog(input: {
  requestId: string;
  questionId: string;
  variantName: string;
  query: string;
  queryWasEmpty: boolean;
  error: unknown;
}) {
  const error = input.error;
  const errorCode =
    error && typeof error === "object" && "code" in error
      ? error.code
      : null;
  return {
    event: "rag.eval.keyword_search.failed",
    requestId: input.requestId,
    questionId: input.questionId,
    variant: input.variantName,
    query: input.query,
    queryWasEmpty: input.queryWasEmpty,
    errorName: error instanceof Error ? error.name : typeof error,
    errorMessage: error instanceof Error ? error.message : String(error),
    errorCode:
      typeof errorCode === "string" || typeof errorCode === "number"
        ? errorCode
        : null,
  };
}

export function extractCitationLabels(answer: string) {
  return [...answer.matchAll(/\[(\d+)\]/g)].map((match) => Number(match[1]));
}

export function createEvaluationCitationDiagnostics(input: {
  requestId: string;
  questionId: string;
  variantName: string;
  generatedAnswer: string;
  parsedAnswer: string;
  extractedCitations: AnswerCitation[];
  sources: AnswerCitation[];
  expectedSourceFile: string;
  expectedPages: number[];
  mustAbstain: boolean;
  citationCorrect: boolean;
}) {
  const extractedLabels = extractCitationLabels(input.generatedAnswer);
  const validSourceIds = new Set(input.sources.map(({ id }) => id));
  const invalidLabels = [...new Set(
    extractedLabels.filter((label) => !validSourceIds.has(label)),
  )];
  const expectedCitations = input.expectedPages.map((pageNumber) => ({
    sourceFile: input.expectedSourceFile,
    pageNumber,
  }));
  const actualCitations = input.extractedCitations.map((citation) => ({
    label: `[${citation.id}]`,
    chunkId: citation.chunkId,
    sourceFile: citation.sourceFile,
    pageNumber: citation.pageNumber,
    sectionTitle: citation.sectionTitle,
  }));
  const matchingActualCitations = actualCitations.filter((citation) =>
    input.expectedPages.includes(citation.pageNumber ?? -1),
  );
  let reason: string;
  if (input.mustAbstain) {
    reason = input.citationCorrect
      ? "No valid citation was parsed and the answer contains the expected abstention."
      : actualCitations.length > 0
        ? "The abstention case produced one or more valid citations."
        : "No valid citations were parsed, but the answer did not contain the expected abstention.";
  } else if (input.citationCorrect) {
    reason = "At least one parsed citation page matches an expected page.";
  } else if (extractedLabels.length === 0) {
    reason = "The generated answer contains no numeric citation markers.";
  } else if (
    actualCitations.length === 0 &&
    invalidLabels.length > 0
  ) {
    reason = "All generated citation labels are invalid and were not resolved to sources.";
  } else if (matchingActualCitations.length === 0) {
    reason = "Parsed citations exist, but none has a page in expectedPages.";
  } else {
    reason = "The existing citation scoring rule returned false.";
  }

  return {
    event: "rag.eval.citation.evaluated",
    requestId: input.requestId,
    questionId: input.questionId,
    variant: input.variantName,
    generatedAnswer: input.generatedAnswer,
    parsedAnswer: input.parsedAnswer,
    containsCitationMarkers: extractedLabels.length > 0,
    extractedCitationLabels: extractedLabels.map((id) => `[${id}]`),
    invalidCitationLabels: invalidLabels.map((id) => `[${id}]`),
    parsedCitationObjects: input.extractedCitations,
    resolvedCitations: actualCitations,
    expectedCitations,
    actualCitations,
    citationAccuracy: input.citationCorrect,
    reason,
    scoringRule:
      "For answerable cases, any parsed citation page in expectedPages passes; source filenames are not compared. Abstention cases require zero citations and the expected abstention text.",
  };
}
