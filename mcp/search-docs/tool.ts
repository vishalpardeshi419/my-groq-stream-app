import { randomUUID } from "node:crypto";
import type { McpServer } from "@modelcontextprotocol/server";
import { retrieveDocumentChunksWithTrace } from "../../lib/rag/retrieve";
import { withRequestTrace } from "../../lib/request-traces";
import {
  searchDocsInputSchema,
  searchDocsOutputSchema,
  type SearchDocsInput,
  type SearchDocsOutput,
} from "./schema";

type SearchDocuments = typeof retrieveDocumentChunksWithTrace;

export function registerSearchDocsTool(
  server: McpServer,
  userId: string,
  searchDocuments: SearchDocuments = retrieveDocumentChunksWithTrace,
) {
  server.registerTool(
    "search_docs",
    {
      title: "Search uploaded documents",
      description:
        "Search only the configured user's uploaded documents using the app's hybrid vector and PostgreSQL full-text retrieval. Use for questions about those documents, not general knowledge. Returns matching chunk text with source IDs, page numbers, and relevance scores; cite source IDs and do not infer facts absent from the returned chunks.",
      inputSchema: searchDocsInputSchema,
      outputSchema: searchDocsOutputSchema,
      annotations: { readOnlyHint: true },
    },
    async ({ query, top_k }: SearchDocsInput) => withRequestTrace("", userId, async () => {
      const { chunks } = await searchDocuments({
        userId,
        query,
        topK: top_k,
        requestId: randomUUID(),
      });
      const output: SearchDocsOutput = {
        results: chunks.map((chunk) => ({
          source_id: chunk.chunk_id,
          document_id: chunk.document_id,
          source_file: chunk.source_file,
          page: chunk.page_number,
          score: chunk.similarity,
          text: chunk.content,
        })),
      };

      return {
        structuredContent: output,
        content: [{ type: "text", text: JSON.stringify(output, null, 2) }],
      };
    }),
  );
}
