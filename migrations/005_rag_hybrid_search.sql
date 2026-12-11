ALTER TABLE rag_chunks
  ADD COLUMN IF NOT EXISTS search_vector tsvector
  GENERATED ALWAYS AS (to_tsvector('simple'::regconfig, content)) STORED;

CREATE INDEX IF NOT EXISTS rag_chunks_search_vector_gin_idx
  ON rag_chunks USING gin (search_vector);
