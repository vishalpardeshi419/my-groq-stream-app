import type { Pool, PoolClient } from "pg";
import {
  RAG_EMBEDDING_MODEL,
  RAG_MAX_SEARCH_RESULTS,
} from "./constants";
import {
  fuseRankedChunks,
  type HybridRankedChunk,
} from "./hybrid-search";

const HYBRID_CANDIDATE_LIMIT = 20;

export type RagSearchChunk = {
  chunk_id: string;
  document_id: string;
  source_file: string;
  page_number: number | null;
  section_title: string | null;
  content: string;
  token_count: number;
  similarity: number;
};

type KeywordSearchChunk = RagSearchChunk & {
  keyword_score: number;
};

export type RagSearchTrace = {
  vectorCandidates: Array<{
    rank: number;
    chunk: RagSearchChunk;
  }>;
  keywordCandidates: Array<{
    rank: number;
    score: number;
    chunk: RagSearchChunk;
  }>;
  fusedCandidates: HybridRankedChunk<RagSearchChunk>[];
  timings?: {
    vectorSearchMs: number;
    keywordSearchMs: number | null;
    rrfMs: number;
    vectorSearchState: "measured" | "unknown";
    keywordSearchState: "measured" | "skipped" | "unknown";
    rrfState: "measured" | "skipped" | "unknown";
  };
};

export type KeywordSearchDiagnosticCandidate = {
  rank: number;
  chunkId: string;
  sourceFile: string;
  pageNumber: number | null;
  sectionTitle: string | null;
  keywordScore: number;
};

export type KeywordSearchDiagnostics = {
  onResults?: (details: {
    query: string;
    queryWasEmpty: boolean;
    candidates: KeywordSearchDiagnosticCandidate[];
  }) => void;
  onError?: (details: {
    query: string;
    queryWasEmpty: boolean;
    error: unknown;
  }) => void;
};

type RagSearchInput = {
  userId: string;
  query: string;
  embedding: number[];
  topK: number;
  candidateCount?: number;
};

function toVectorLiteral(vector: number[]) {
  return `[${vector.join(",")}]`;
}

function getSearchLimits(input: RagSearchInput) {
  const topK = Math.min(
    Math.max(Math.trunc(input.topK), 1),
    RAG_MAX_SEARCH_RESULTS,
  );
  const resultCount = Math.max(
    topK,
    Math.min(
      input.candidateCount ?? topK,
      HYBRID_CANDIDATE_LIMIT,
    ),
  );
  return {
    resultCount,
    candidateLimit: Math.max(HYBRID_CANDIDATE_LIMIT, resultCount),
  };
}

async function getVectorCandidates(
  queryExecutor: Pool | PoolClient,
  input: RagSearchInput,
  vector: string,
  candidateLimit: number,
) {
  const result = await queryExecutor.query<RagSearchChunk>(
    `SELECT
       chunks.id AS chunk_id,
       documents.id AS document_id,
       documents.source_file,
       chunks.page_number,
       chunks.section_title,
       chunks.content,
       chunks.token_count,
       1 - (chunks.embedding <=> $1::vector) AS similarity
     FROM rag_chunks AS chunks
     INNER JOIN rag_documents AS documents
       ON documents.id = chunks.document_id
     WHERE documents.user_id = $2
       AND documents.embedding_model = $3
     ORDER BY chunks.embedding <=> $1::vector
     LIMIT $4`,
    [vector, input.userId, RAG_EMBEDDING_MODEL, candidateLimit],
  );
  return result.rows;
}

async function getKeywordCandidates(
  queryExecutor: Pool | PoolClient,
  input: RagSearchInput,
  vector: string,
  candidateLimit: number,
) {
  const result = await queryExecutor.query<KeywordSearchChunk>(
    `SELECT
       chunks.id AS chunk_id,
       documents.id AS document_id,
       documents.source_file,
       chunks.page_number,
       chunks.section_title,
       chunks.content,
       chunks.token_count,
       1 - (chunks.embedding <=> $1::vector) AS similarity,
       ts_rank_cd(
         chunks.search_vector,
         plainto_tsquery('simple', $5)
       ) AS keyword_score
     FROM rag_chunks AS chunks
     INNER JOIN rag_documents AS documents
       ON documents.id = chunks.document_id
     WHERE documents.user_id = $2
       AND documents.embedding_model = $3
       AND chunks.search_vector @@ plainto_tsquery('simple', $5)
     ORDER BY
       ts_rank_cd(
         chunks.search_vector,
         plainto_tsquery('simple', $5)
       ) DESC,
       chunks.id
     LIMIT $4`,
    [
      vector,
      input.userId,
      RAG_EMBEDDING_MODEL,
      candidateLimit,
      input.query,
    ],
  );
  return result.rows;
}

function withoutKeywordScore({ keyword_score: _score, ...chunk }: KeywordSearchChunk) {
  void _score;
  return chunk;
}

export async function searchRagChunks(
  queryExecutor: Pool | PoolClient,
  input: RagSearchInput & { strategy?: "vector" | "hybrid" },
) {
  const { resultCount, candidateLimit } = getSearchLimits(input);
  const vector = toVectorLiteral(input.embedding);
  const vectorCandidates = await getVectorCandidates(
    queryExecutor,
    input,
    vector,
    candidateLimit,
  );

  if (input.strategy === "vector") {
    return vectorCandidates.slice(0, resultCount);
  }

  const keywordCandidates = await getKeywordCandidates(
    queryExecutor,
    input,
    vector,
    candidateLimit,
  );
  return fuseRankedChunks(
    vectorCandidates,
    keywordCandidates.map(withoutKeywordScore),
    resultCount,
  );
}

export async function searchRagChunksWithTrace(
  queryExecutor: Pool | PoolClient,
  input: RagSearchInput & { strategy?: "vector" | "hybrid" },
  diagnostics?: KeywordSearchDiagnostics,
) {
  const { resultCount, candidateLimit } = getSearchLimits(input);
  const vector = toVectorLiteral(input.embedding);
  if (input.strategy === "vector") {
    const vectorStartedAt = Date.now();
    const vectorCandidates = await getVectorCandidates(
      queryExecutor,
      input,
      vector,
      candidateLimit,
    );
    const vectorSearchMs = Math.max(0, Date.now() - vectorStartedAt);
    return {
      results: vectorCandidates.slice(0, resultCount),
      trace: {
        vectorCandidates: vectorCandidates.map((chunk, index) => ({
          rank: index + 1,
          chunk,
        })),
        keywordCandidates: [],
        fusedCandidates: [],
        timings: {
          vectorSearchMs,
          keywordSearchMs: null,
          rrfMs: 0,
          vectorSearchState: "measured" as const,
          keywordSearchState: "skipped" as const,
          rrfState: "skipped" as const,
        },
      },
    };
  }

  const vectorStartedAt = Date.now();
  const keywordStartedAt = Date.now();
  let vectorSearchMs = 0;
  let keywordSearchMs = 0;
  const vectorPromise = getVectorCandidates(
    queryExecutor,
    input,
    vector,
    candidateLimit,
  ).then(
    (candidates) => {
      vectorSearchMs = Math.max(0, Date.now() - vectorStartedAt);
      return candidates;
    },
  );
  const keywordPromise = getKeywordCandidates(
    queryExecutor,
    input,
    vector,
    candidateLimit,
  ).then(
    (candidates) => {
      keywordSearchMs = Math.max(0, Date.now() - keywordStartedAt);
      diagnostics?.onResults?.({
        query: input.query,
        queryWasEmpty: input.query.trim().length === 0,
        candidates: candidates.map((chunk, index) => ({
          rank: index + 1,
          chunkId: chunk.chunk_id,
          sourceFile: chunk.source_file,
          pageNumber: chunk.page_number,
          sectionTitle: chunk.section_title,
          keywordScore: chunk.keyword_score,
        })),
      });
      return candidates;
    },
    (error: unknown) => {
      diagnostics?.onError?.({
        query: input.query,
        queryWasEmpty: input.query.trim().length === 0,
        error,
      });
      throw error;
    },
  );
  const [vectorCandidates, keywordCandidates] = await Promise.all([
    vectorPromise,
    keywordPromise,
  ]);
  const vectorTrace = vectorCandidates.map((chunk, index) => ({
    rank: index + 1,
    chunk,
  }));
  const rrfStartedAt = Date.now();
  const fusedCandidates = fuseRankedChunks(
    vectorCandidates,
    keywordCandidates.map(withoutKeywordScore),
    resultCount,
  );
  const rrfMs = Math.max(0, Date.now() - rrfStartedAt);

  const trace: RagSearchTrace = {
    vectorCandidates: vectorTrace,
    keywordCandidates: keywordCandidates.map(
      ({ keyword_score: score, ...chunk }, index) => ({
        rank: index + 1,
        score,
        chunk,
      }),
    ),
    fusedCandidates,
    timings: {
      vectorSearchMs,
      keywordSearchMs,
      rrfMs,
      vectorSearchState: "measured" as const,
      keywordSearchState: "measured" as const,
      rrfState: "measured" as const,
    },
  };

  return { results: fusedCandidates, trace };
}
