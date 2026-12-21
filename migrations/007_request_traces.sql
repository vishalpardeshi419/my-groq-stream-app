CREATE TABLE IF NOT EXISTS request_traces (
  request_id uuid PRIMARY KEY,
  user_id text NOT NULL REFERENCES "user"(id) ON DELETE CASCADE,
  question text NOT NULL,
  intent text,
  answer_path text,
  sub_queries jsonb NOT NULL DEFAULT '[]'::jsonb,
  chunks jsonb NOT NULL DEFAULT '[]'::jsonb,
  tool_calls jsonb NOT NULL DEFAULT '[]'::jsonb,
  input_tokens integer,
  output_tokens integer,
  total_latency_ms integer NOT NULL,
  planning_latency_ms integer,
  retrieval_latency_ms integer,
  model_latency_ms integer,
  outcome text NOT NULL CHECK (
    outcome IN (
      'answered',
      'partial',
      'not-covered',
      'service-error',
      'rate-limited',
      'timed-out'
    )
  ),
  estimated_cost_usd numeric(12, 8),
  started_at timestamptz NOT NULL,
  finished_at timestamptz NOT NULL
);

CREATE INDEX IF NOT EXISTS request_traces_owner_started_idx
  ON request_traces (user_id, started_at DESC);
