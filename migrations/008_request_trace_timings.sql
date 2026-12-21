ALTER TABLE request_traces
  ADD COLUMN IF NOT EXISTS planning_model_ms integer,
  ADD COLUMN IF NOT EXISTS retrieval_model_ms integer,
  ADD COLUMN IF NOT EXISTS answer_model_ms integer,
  ADD COLUMN IF NOT EXISTS embedding_ms integer,
  ADD COLUMN IF NOT EXISTS vector_search_ms integer,
  ADD COLUMN IF NOT EXISTS keyword_search_ms integer,
  ADD COLUMN IF NOT EXISTS rrf_ms integer,
  ADD COLUMN IF NOT EXISTS reranking_ms integer,
  ADD COLUMN IF NOT EXISTS time_to_first_token_ms integer,
  ADD COLUMN IF NOT EXISTS answer_stream_ms integer,
  ADD COLUMN IF NOT EXISTS stage_metrics jsonb NOT NULL DEFAULT '{}'::jsonb;
