import { embedQuery } from "./embeddings";
import { logStructuredEvent } from "../llm";
import {
  rerankDocumentChunks,
  rewriteQueryForRetrieval,
} from "./experimental";
import {
  searchDocumentChunksWithTrace,
} from "./store";
import {
  createRetrievalLogDetails,
  createRetrievalTrace,
  type RetrievalTrace,
} from "./retrieval-trace";

const RERANK_CANDIDATE_COUNT = 20;

type RetrieveDocumentChunksInput = {
  userId: string;
  query: string;
  topK: number;
  requestId: string;
  chatId?: string;
  signal?: AbortSignal;
  rewrite?: boolean;
};

export async function retrieveDocumentChunksWithTrace(
  input: RetrieveDocumentChunksInput,
): Promise<{ chunks: Awaited<ReturnType<typeof searchDocumentChunksWithTrace>>["results"]; trace: RetrievalTrace }> {
  const retrievalStartedAt = Date.now();
  const rewriteEnabled =
    input.rewrite ?? process.env.RAG_QUERY_REWRITE === "true";
  const rerankEnabled = process.env.RAG_RERANKING === "true";
  const searchQuery = rewriteEnabled
    ? await rewriteQueryForRetrieval(input.query, {
        requestId: input.requestId,
        signal: input.signal,
      })
    : input.query;
  const embeddingStartedAt = Date.now();
  const embedding = await embedQuery(searchQuery);
  const embeddingMs = Math.max(0, Date.now() - embeddingStartedAt);
  const search = await searchDocumentChunksWithTrace({
    userId: input.userId,
    query: searchQuery,
    embedding,
    topK: input.topK,
    candidateCount: rerankEnabled
      ? RERANK_CANDIDATE_COUNT
      : input.topK,
  });

  const rerankingStartedAt = rerankEnabled ? Date.now() : null;
  const chunks = rerankEnabled
    ? await rerankDocumentChunks(input.query, search.results, input.topK, {
        requestId: input.requestId,
        signal: input.signal,
      })
    : search.results.slice(0, input.topK);
  const rerankingMs = rerankingStartedAt === null
    ? null
    : Math.max(0, Date.now() - rerankingStartedAt);
  const trace = createRetrievalTrace({
    originalQuery: input.query,
    searchQuery,
    queryRewritten: rewriteEnabled,
    rerankingEnabled: rerankEnabled,
    searchTrace: search.trace,
    finalChunks: chunks,
  });
  trace.timings = {
    embeddingMs,
    embeddingState: "measured",
    vectorSearchMs: trace.timings?.vectorSearchMs ?? null,
    keywordSearchMs: trace.timings?.keywordSearchMs ?? null,
    rrfMs: trace.timings?.rrfMs ?? null,
    rerankingMs,
    rerankingState: rerankEnabled ? "measured" : "skipped",
  };
  logStructuredEvent("rag.retrieval.completed", {
    requestId: input.requestId,
    ...(input.chatId ? { chatId: input.chatId } : {}),
    latencyMs: Date.now() - retrievalStartedAt,
    ...createRetrievalLogDetails(trace),
  }, {
    query: input.query,
    searchQuery,
    chunks: chunks.map((chunk) => ({
      chunkId: chunk.chunk_id,
      sourceFile: chunk.source_file,
      pageNumber: chunk.page_number,
      sectionTitle: chunk.section_title,
      content: chunk.content,
    })),
  });

  return { chunks, trace };
}

export async function retrieveDocumentChunks(
  input: RetrieveDocumentChunksInput,
) {
  const { chunks } = await retrieveDocumentChunksWithTrace(input);
  return chunks;
}
