import { buildDocumentAnswerPrompt } from "./answer";
import {
  RECIPROCAL_RANK_CONSTANT,
  type HybridRankedChunk,
} from "./hybrid-search";
import type { RagSearchChunk, RagSearchTrace } from "./search";

type PromptChunkSource = {
  label: string;
  chunkId: string;
  sourceFile: string;
  pageNumber: number | null;
  sectionTitle: string | null;
};

export type RetrievalTraceCandidate = {
  rank: number;
  chunkId: string;
  sourceFile: string;
  pageNumber: number | null;
  sectionTitle: string | null;
  tokenCount: number;
  similarity: number;
  keywordScore?: number;
  rrfScore?: number;
  vectorRank?: number | null;
  keywordRank?: number | null;
};

export type RetrievalTrace = {
  answerModelCalled: boolean;
  query: {
    original: string;
    search: string;
    rewritten: boolean;
  };
  method: {
    vectorRanking: string;
    keywordRanking: string;
    fusion: string;
    rrfConstant: number;
    rerankingEnabled: boolean;
  };
  vectorCandidates: RetrievalTraceCandidate[];
  keywordCandidates: RetrievalTraceCandidate[];
  fusedCandidates: RetrievalTraceCandidate[];
  promptChunks: PromptChunkSource[];
  promptContext: string;
  timings?: {
    embeddingMs: number | null;
    embeddingState: "measured" | "skipped" | "unknown";
    vectorSearchMs: number | null;
    keywordSearchMs: number | null;
    rrfMs: number | null;
    rerankingMs: number | null;
    rerankingState: "measured" | "skipped" | "unknown";
  };
};

function chunkMetadata(chunk: RagSearchChunk) {
  return {
    chunkId: chunk.chunk_id,
    sourceFile: chunk.source_file,
    pageNumber: chunk.page_number,
    sectionTitle: chunk.section_title,
    tokenCount: chunk.token_count,
    similarity: chunk.similarity,
  };
}

function toFusedTraceCandidate(
  chunk: HybridRankedChunk<RagSearchChunk>,
  rank: number,
): RetrievalTraceCandidate {
  return {
    rank,
    ...chunkMetadata(chunk),
    rrfScore: chunk.hybrid_score,
    vectorRank: chunk.vector_rank,
    keywordRank: chunk.keyword_rank,
  };
}

export function createRetrievalTrace(input: {
  originalQuery: string;
  searchQuery: string;
  queryRewritten: boolean;
  rerankingEnabled: boolean;
  searchTrace: RagSearchTrace;
  finalChunks: RagSearchChunk[];
}): RetrievalTrace {
  const answerPrompt = buildDocumentAnswerPrompt(input.finalChunks);
  return {
    answerModelCalled: true,
    query: {
      original: input.originalQuery,
      search: input.searchQuery,
      rewritten: input.queryRewritten,
    },
    method: {
      vectorRanking: "pgvector cosine similarity",
      keywordRanking: "PostgreSQL full-text ts_rank_cd",
      fusion: "Reciprocal Rank Fusion",
      rrfConstant: RECIPROCAL_RANK_CONSTANT,
      rerankingEnabled: input.rerankingEnabled,
    },
    vectorCandidates: input.searchTrace.vectorCandidates.map(
      ({ rank, chunk }) => ({
        rank,
        ...chunkMetadata(chunk),
      }),
    ),
    keywordCandidates: input.searchTrace.keywordCandidates.map(
      ({ rank, score, chunk }) => ({
        rank,
        ...chunkMetadata(chunk),
        keywordScore: score,
      }),
    ),
    fusedCandidates: input.searchTrace.fusedCandidates.map(
      toFusedTraceCandidate,
    ),
    promptChunks: answerPrompt.sources.map((source) => ({
      label: `[${source.id}]`,
      chunkId: source.chunkId,
      sourceFile: source.sourceFile,
      pageNumber: source.pageNumber,
      sectionTitle: source.sectionTitle,
    })),
    promptContext: answerPrompt.context,
    timings: {
      embeddingMs: null,
      embeddingState: "unknown",
      vectorSearchMs: input.searchTrace.timings?.vectorSearchMs ?? null,
      keywordSearchMs: input.searchTrace.timings?.keywordSearchMs ?? null,
      rrfMs: input.searchTrace.timings?.rrfMs ?? null,
      rerankingMs: null,
      rerankingState: input.rerankingEnabled ? "unknown" : "skipped",
    },
  };
}

function roundedScore(score: number) {
  return Number(score.toFixed(6));
}

export function createRetrievalLogDetails(trace: RetrievalTrace) {
  return {
    retrievalStrategy: "hybrid",
    vectorRanking: trace.method.vectorRanking,
    keywordRanking: trace.method.keywordRanking,
    fusion: trace.method.fusion,
    rrfConstant: trace.method.rrfConstant,
    queryRewriteEnabled: trace.query.rewritten,
    rerankingEnabled: trace.method.rerankingEnabled,
    originalQueryCharacters: trace.query.original.length,
    searchQueryCharacters: trace.query.search.length,
    vectorCandidates: trace.vectorCandidates.map(
      ({ chunkId, rank, similarity }) => ({
        chunkId,
        rank,
        similarity: roundedScore(similarity),
      }),
    ),
    keywordCandidates: trace.keywordCandidates.map(
      ({ chunkId, rank, keywordScore }) => ({
        chunkId,
        rank,
        keywordScore:
          keywordScore == null ? null : roundedScore(keywordScore),
      }),
    ),
    fusedCandidates: trace.fusedCandidates.map(
      ({ chunkId, rank, rrfScore, vectorRank, keywordRank }) => ({
        chunkId,
        rank,
        rrfScore: rrfScore == null ? null : roundedScore(rrfScore),
        vectorRank,
        keywordRank,
      }),
    ),
    promptChunks: trace.promptChunks.map(({ chunkId, pageNumber }) => {
      const candidate =
        trace.fusedCandidates.find((item) => item.chunkId === chunkId) ??
        trace.vectorCandidates.find((item) => item.chunkId === chunkId);
      return {
        chunkId,
        pageNumber,
        rrfScore: candidate?.rrfScore ?? null,
        score: candidate?.similarity ?? null,
      };
    }),
    promptChunkIds: trace.promptChunks.map(({ chunkId }) => chunkId),
    timings: trace.timings,
  };
}
