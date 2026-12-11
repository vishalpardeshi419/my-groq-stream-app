import {
  decode,
  encode,
} from "gpt-tokenizer/encoding/cl100k_base";
import {
  RAG_CHUNK_OVERLAP_TOKENS,
  RAG_CHUNK_SIZE_TOKENS,
} from "./constants";

const TOKENIZER_OPTIONS = { disallowedSpecial: new Set<string>() };

export type DocumentSection = {
  text: string;
  pageNumber: number | null;
  sectionTitle: string | null;
};

export type DocumentChunk = DocumentSection & {
  chunkIndex: number;
  tokenCount: number;
};

export type ChunkingOptions = {
  chunkSizeTokens?: number;
  overlapTokens?: number;
};

export function countDocumentTokens(sections: DocumentSection[]) {
  return sections.reduce(
    (total, section) =>
      total + encode(section.text, TOKENIZER_OPTIONS).length,
    0,
  );
}

export function chunkDocumentSections(
  sections: DocumentSection[],
  options: ChunkingOptions = {},
) {
  const chunkSizeTokens =
    options.chunkSizeTokens ?? RAG_CHUNK_SIZE_TOKENS;
  const overlapTokens =
    options.overlapTokens ?? RAG_CHUNK_OVERLAP_TOKENS;
  if (
    !Number.isInteger(chunkSizeTokens) ||
    chunkSizeTokens < 1 ||
    !Number.isInteger(overlapTokens) ||
    overlapTokens < 0 ||
    overlapTokens >= chunkSizeTokens
  ) {
    throw new Error("Chunk size and overlap must be valid positive token counts.");
  }

  const chunks: DocumentChunk[] = [];

  for (const section of sections) {
    const tokens = encode(section.text, TOKENIZER_OPTIONS);
    for (let start = 0; start < tokens.length; ) {
      const end = Math.min(start + chunkSizeTokens, tokens.length);
      const text = decode(tokens.slice(start, end)).trim();

      if (text) {
        chunks.push({
          chunkIndex: chunks.length,
          text,
          pageNumber: section.pageNumber,
          sectionTitle: section.sectionTitle,
          tokenCount: end - start,
        });
      }

      if (end === tokens.length) break;
      start = end - overlapTokens;
    }
  }

  return chunks;
}
