CREATE TABLE orders (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  order_id text NOT NULL UNIQUE CHECK (length(trim(order_id)) BETWEEN 1 AND 32),
  amount numeric(12, 2) NOT NULL CHECK (amount >= 0),
  currency text NOT NULL CHECK (currency ~ '^[A-Z]{3}$'),
  days_since_purchase integer NOT NULL CHECK (days_since_purchase >= 0),
  status text NOT NULL CHECK (
    status IN ('processing', 'shipped', 'delivered', 'cancelled', 'refunded')
  ),
  opened boolean NOT NULL,
  version integer NOT NULL DEFAULT 0 CHECK (version >= 0),
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX orders_status_idx ON orders (status);

CREATE TABLE order_approval_executions (
  chat_id uuid NOT NULL,
  approval_id text NOT NULL,
  order_id text NOT NULL,
  expected_version integer NOT NULL,
  patch jsonb NOT NULL,
  result jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (chat_id, approval_id)
);
