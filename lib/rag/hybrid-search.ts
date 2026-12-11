export type RankedChunk = {
  chunk_id: string;
};

export type HybridRankedChunk<T extends RankedChunk> = T & {
  hybrid_score: number;
  vector_rank: number | null;
  keyword_rank: number | null;
};

type FusedChunk<T extends RankedChunk> = {
  chunk: T;
  score: number;
  vectorRank: number | null;
  keywordRank: number | null;
};

export const RECIPROCAL_RANK_CONSTANT = 60;

export function fuseRankedChunks<T extends RankedChunk>(
  vectorResults: T[],
  keywordResults: T[],
  topK: number,
): HybridRankedChunk<T>[] {
  const fused = new Map<string, FusedChunk<T>>();
  const addRankedResults = (
    results: T[],
    source: "vector" | "keyword",
  ) => {
    results.forEach((chunk, index) => {
      const rank = index + 1;
      const current = fused.get(chunk.chunk_id) ?? {
        chunk,
        score: 0,
        vectorRank: null,
        keywordRank: null,
      };
      current.score += 1 / (RECIPROCAL_RANK_CONSTANT + rank);
      if (source === "vector") {
        current.vectorRank = rank;
      } else {
        current.keywordRank = rank;
      }
      fused.set(chunk.chunk_id, current);
    });
  };

  addRankedResults(vectorResults, "vector");
  addRankedResults(keywordResults, "keyword");

  return [...fused.values()]
    .sort(
      (left, right) =>
        right.score - left.score ||
        left.chunk.chunk_id.localeCompare(right.chunk.chunk_id),
    )
    .slice(0, topK)
    .map(({ chunk, score, vectorRank, keywordRank }) => ({
      ...chunk,
      hybrid_score: score,
      vector_rank: vectorRank,
      keyword_rank: keywordRank,
    }));
}
