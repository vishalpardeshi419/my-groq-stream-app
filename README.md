# Groq Streaming Chat

A Next.js chat UI powered by Groq and the AI SDK. The chat interface is available at `/ui/root`; the root route (`/`) is still the default Next.js starter page.

## Requirements

- Node.js 22 or newer
- A Groq API key with access to `openai/gpt-oss-120b`

## Setup

Install dependencies:

```bash
npm install
```

Create `.env.local` in the project root using `.env.example` as a template. Set the
Groq and OpenWeather keys, `DATABASE_URL` when using a non-default database, and
the authentication/email values described below.

```env
GROQ_API_KEY=your_groq_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
# Optional. Enables cross-provider fallback when Groq retries would exceed the request budget.
OPENAI_API_KEY=your_openai_api_key
# Optional. Defaults to gpt-4.1-mini when OPENAI_API_KEY is set.
OPENAI_FALLBACK_MODEL=gpt-4.1-mini
# Optional. Defaults to 120000 input tokens.
MAX_INPUT_TOKENS=120000
# Optional. Defaults to 7000 input tokens for Groq's 8000-token TPM tier.
GROQ_MAX_INPUT_TOKENS=7000
# Optional. Enables raw prompt and response logging; keep disabled in production by default.
LLM_LOG_CONTENT=false
# Required for document upload and search embeddings; keep server-side only.
GEMINI_API_KEY=your_gemini_api_key
# Optional chaos switches; uncomment only for controlled local testing.
# AGENT_FAULT_MODE=timeout
# AGENT_FAULT_RATE=0.5
# LLM_FAULT_MODE=http-500
# LLM_FAULT_RATE=0.5
```

For authentication, also configure:

```env
BETTER_AUTH_SECRET= # Generate with: openssl rand -base64 32
BETTER_AUTH_URL=http://localhost:3000
GOOGLE_CLIENT_ID=
GOOGLE_CLIENT_SECRET=
SMTP_HOST=
SMTP_PORT=587
SMTP_USER=
SMTP_PASSWORD=
SMTP_FROM=
```

`BETTER_AUTH_SECRET` and `BETTER_AUTH_URL` are required in production. Google
credentials enable Google sign-in; email verification and password reset require a
working SMTP account. Never expose these values through `NEXT_PUBLIC_*`.

Apply the versioned schema before starting the application:

```bash
npm run db:migrate
npm run dev
```

Chat order tools use PostgreSQL. To initialize the demo order without
overwriting an existing order, run:

```bash
npm run db:seed-orders
```

The order integration tests require a dedicated PostgreSQL database. The store
test creates and drops a uniquely named schema. The chat-route test deletes
orders, approvals, and sessions in the test database before and after each
case, and removes its test user fixtures, so use a dedicated database whose name
starts with `orders_chat_test_`.
Apply migrations to it, then set `TEST_DATABASE_URL` before running:

```bash
npm run test:orders-db
npm run test:chat-orders-db
```

Order approval expiry is configured by `ORDER_APPROVAL_TTL_SECONDS` in
`lib/order-store.ts`. It is currently set to 3 seconds for local testing; use
1800 seconds for 30-minute approvals. Approvals include a server-owned version
snapshot. Stale or expired approvals cannot update an order, and editing
the target order requires a new approval. The demo orders are shared data, not
user-owned records; chat sessions remain owner-scoped.
Any other writer to the orders table must also increment `version` on every
change so pending approvals detect conflicts.

The migration runner creates Better Auth tables and adds a nullable `user_id` to
`chat_agent_sessions`. Existing anonymous rows remain in place with `user_id = NULL`;
they are inaccessible through the chat API and are not automatically claimed by a
newly signed-in account. Chat now requires sign-in. New chats are stored under the
user ID from the server-verified session. The migration deliberately does not make
`user_id` non-null.

In Google Cloud Console, create an OAuth 2.0 Web application client, configure the
authorized JavaScript origin as `http://localhost:3000` (and the production origin),
and add the authorized redirect URI
`http://localhost:3000/api/auth/callback/google` (plus its production equivalent).
Google handles proof of Google identity and any Google-side MFA. The app’s TOTP
second factor applies to email/password sign-ins; Google sign-in is not represented
as application-managed 2FA.

If a verification message is missed, users can request another at
`/resend-verification`. The response is intentionally generic and requests are
rate-limited.

Passkeys/WebAuthn are a suitable future addition: they are phishing-resistant and
Better Auth has a passkey plugin, but this implementation does not enable them.

Security implementation notes:

- Passwords use Argon2id; sessions, verification links, and rate-limit counters are
  stored in PostgreSQL. OAuth tokens are encrypted by Better Auth at rest.
- Better Auth’s TOTP plugin stores recovery codes encrypted (not as one-way hashes)
  because it must retrieve the codes to verify them. It enforces one-time use and
  account lockout, but its TOTP verifier currently does not expose replay detection
  for previously accepted codes. These are known differences from the requested
  hash-only recovery storage and TOTP replay prevention, so do not treat this
  implementation as production-ready until they are addressed and tested.
- The repository's current Next.js 16.4.2 release is affected by published security
  advisories; upgrade to a fixed Next.js release before production deployment.

Start the development server:

```bash
npm run dev
```

Open [http://localhost:3000/ui/root](http://localhost:3000/ui/root).
Open [http://localhost:3000/logs](http://localhost:3000/logs) to view development runtime logs.

## Document ingestion (Days 8–9)

Document embeddings use Google's `gemini-embedding-001` model through the
`@google/genai` SDK. Set `GEMINI_API_KEY` in the server environment; never use a
`NEXT_PUBLIC_` prefix. Uploaded chunk text and search queries are sent to the
Gemini API for embedding. Document chunks use the `RETRIEVAL_DOCUMENT` task type,
search queries use `RETRIEVAL_QUERY`, and responses are reduced to 768
dimensions and L2-normalized before storage.

Stop the app and run this one-time schema and re-embedding step:

```bash
npm run db:migrate
npm run rag:reembed
npm run dev
```

The migration adds a 768-dimensional vector column while retaining the old
1536-dimensional vectors. The one-time re-embedding command rebuilds vectors
from stored chunk text with Gemini and only drops the old vectors after every
document has been re-embedded. Ensure `GEMINI_API_KEY` is configured before
running the command. Documents and chunk text are preserved; on a fresh
database, the backfill simply finalizes the 768-dimensional schema without
calling the embedding API. UI uploads create embeddings automatically.

Sign in and open `/documents` (also linked from the chat header).

Upload a PDF, DOCX, Markdown, or UTF-8 TXT file up to 10 MB. The application
extracts text, shows a preview, splits it into 500-token chunks with 75-token
overlap, and creates 768-dimensional Gemini embeddings. Markdown and DOCX
headings are retained as section metadata; PDF pages are indexed separately.
Scanned PDF pages are rendered and OCRed locally with Tesseract; install
Tesseract with English language data (`brew install tesseract` on macOS, or
`tesseract-ocr` and `tesseract-ocr-eng` on Debian/Ubuntu). Set `TESSERACT_LANG`
to a Tesseract language code or language combination when needed; it defaults
to `eng`. OCR has a two-minute processing timeout and does not send documents
to an OCR service. Each account's documents and search results are scoped to
its verified server-side session.

Use **Search indexed chunks** to inspect hybrid-ranked matches, or **Ask your
documents** to run the retrieval-augmented answer flow. Questions use
the same Gemini query embedding model as search. Retrieval now takes up to 20
vector-ranked and 20 PostgreSQL full-text-ranked candidates, combines their
ranks with reciprocal-rank fusion, and returns the best five chunks. The
keyword branch uses PostgreSQL `ts_rank_cd` with the `simple` text-search
configuration; this is full-text keyword ranking, not a dedicated BM25 engine.
Compound, comparison, and multi-question prompts are decomposed into at most
four standalone sub-queries before retrieval. Each sub-query uses the existing
hybrid search independently; results are deduplicated and merged, with one
above-threshold chunk reserved for every covered sub-query. A cosine-similarity
threshold of `0.55` determines document coverage. The answer model sees only
the merged, relevant excerpts, must cite factual claims, and identifies
uncovered parts. Citation labels map back to source file, page, and section
metadata; answers with missing or invalid citations are retried once with
stricter instructions and are not treated as verified if they still fail.
Retrieval and citations are scoped to the signed-in user's documents.

After a document-grounded answer, expand **How retrieval selected this answer**
to inspect the original and search queries, vector candidates and cosine
similarities, full-text candidates and `ts_rank_cd` scores, RRF ranks/scores,
and whether reranking was enabled. **Exact document context sent to Groq**
shows the labeled excerpts placed in the system prompt. The
`rag.retrieval.completed` server event logs candidate IDs, ranks, scores, and
feature flags, but omits document content. `rag.question.plan` and
`rag.question.retrieval` include the original and cleaned question,
decomposition decision and output, sub-queries, per-query coverage, and their
top scores for threshold tuning. If answer
generation fails after retrieval completes, the document workspace still shows
this trace beside the error and provides a request ID; the server's
`rag.answer.failed` event includes the internal error message for diagnosis.

Run `npm run db:migrate` after updating to apply migration 005, which adds the
generated full-text search vector and its GIN index. Existing chunk content and
Gemini embeddings are retained.

The checked-in retrieval eval uses three synthetic, pre-ranked candidate-list
cases to verify that RRF can recover exact-identifier matches while retaining a
vector-only semantic match. It tests the fusion logic, not live PostgreSQL
ranking, Gemini embeddings, Groq answer correctness, or end-to-end latency.
Curate representative questions with expected source chunks before using these
fixture results to make production-quality claims. Reranking, query rewriting,
and chunk-size tuning have not been evaluated or changed. Changing the embedding
model or vector dimensions requires re-embedding stored documents and updating
the matching database schema.

| Variant | Retrieval hit rate@3 | Answer correctness | Latency | Verdict |
| --- | ---: | --- | --- | --- |
| Vector-only baseline | 1/3 (33%) | Not measured; no LLM evaluation | Not measured; no DB/API calls | Baseline on synthetic candidates |
| + PostgreSQL full-text + vector RRF | 3/3 (100%) | Not measured; retrieved evidence only | Not measured; no DB/API calls | Better exact-identifier coverage in this fixture |
| + Reranker | Not covered by this synthetic fusion fixture | Not measured | Not measured | See the live experiment runner below |

### RAG improvement experiments

`npm run rag:eval` runs a separate live evaluation against the supplied
`pdf/js-intro.pdf` and the 12 curated cases in `eval/rag-js-intro.json`. It
compares vector-only retrieval, current hybrid RRF, hybrid plus reranking,
hybrid plus query rewriting, and 300/500/800-token chunk sizes one at a time.
The runner uses Gemini embeddings and Groq answers, creates temporary PostgreSQL
tables inside a transaction, and rolls the transaction back; it does not write
to a user's indexed documents. It prints retrieval hit rate, phrase-rubric
answer correctness, citation-page accuracy, and median query latency. The
answer score is a deterministic check against the case's required claim phrases,
not a human or model judge.

Run a short trial with:

```bash
npm run rag:eval -- --limit=3 --delay-ms=20000
```

The delay defaults to 10 seconds between external Gemini and Groq requests,
including embedding requests and provider retries, to help stay within provider
rate limits. Use `--delay-ms=0` to disable pacing. Configured pacing is excluded
from reported latency. The evaluator caches document chunks and embeddings by
chunk size, so variants at the same size reuse them. Logs report the active
variant, document embedding API calls, cached embedding reuses, and retry
attempts. Omit `--limit` to run all cases; at the default pacing, the full run
may take 30 minutes or more depending on chunk counts and retries. Results from
this single PDF are a local experiment, not a general benchmark.

Add `--trace` to print one `rag.eval.retrieval.trace` JSON event per evaluated
question and variant. Each event shows the original and search queries, vector
and full-text candidate ranks and scores, RRF results where applicable, final
prompt source IDs, the exact system prompt sent to the answer model, and a
`requestId` that correlates the trace with the LLM lifecycle logs. The
flag also logs keyword-search results/errors, label-to-source mappings, the
complete generated answer and model identity, extracted/invalid citation labels,
resolved/expected citations, and the unchanged citation score with its reason.
Trace output includes user queries, document text, and generated answers; use it
only in a controlled environment and avoid sharing it publicly.

```bash
npm run rag:eval -- --limit=1 --delay-ms=10000 --trace
```

Initial live pilot (first three answerable questions; 2026-12-01):

| Variant | Retrieval hit@5 | Answer claim rubric | Citation page accuracy | Median latency |
| --- | ---: | ---: | ---: | ---: |
| Vector-only baseline, 500 tokens | 100% | 67% | 0% | 1,774 ms |
| Hybrid RRF, 500 tokens | 100% | 67% | 100% | 2,108 ms |
| + Reranker | 100% | 67% | 0% | 3,557 ms |
| + Query rewrite | 100% | 100% | 33% | 2,381 ms |
| Hybrid RRF, 300-token chunks | 100% | 33% | 33% | 1,787 ms |
| Hybrid RRF, 800-token chunks | 100% | 100% | 33% | 1,913 ms |

This pilot is too small to select a winner: every variant retrieved the expected
page, while answer and citation results varied. It does not justify enabling
reranking or query rewriting by default or changing the production chunk size.
The pilot did not include the dataset's abstention case.
The evaluation uses temporary tables without the production HNSW index, so its
latency is not a production database benchmark.

Reranking and query rewriting are implemented but disabled by default while
results are reviewed. Set `RAG_RERANKING=true` or `RAG_QUERY_REWRITE=true` in the
server environment to enable either independently. Query rewriting changes only
the retrieval query; the original question still goes to answer generation.
Reranking sees the top 20 fused candidates, receives bounded excerpts, and can
only reorder existing chunks, so citation metadata is preserved. Chunk-size
variants are evaluated in the runner; production ingestion remains at 500 tokens
until an eval justifies changing it and the database chunk constraint is updated.

The configured evaluation database does not provide the `pg_search` extension.
Keyword retrieval therefore remains PostgreSQL full-text `ts_rank_cd` plus
vector search and RRF; this is not literal BM25. Do not enable a BM25-specific
migration or claim BM25 results unless the target database supports that
extension.

## Chat behavior

- The client uses AI SDK's UI message stream to receive Groq responses and transient request metrics.
- Document-grounded mode is the default for new questions and requires sign-in. It retrieves each decomposed sub-query from only that account's documents and routes on the named `0.55` cosine-similarity threshold, not on the answer model's opinion. A question classified as general knowledge bypasses document retrieval; ambiguous questions prefer retrieval. When no sub-query passes, the answer-generation model is not called and the UI explains that the uploaded document lacks enough information. The checkbox enables a general-knowledge fallback for ambiguous questions with no relevant chunks; explicit document questions never fall back.
- Document answers use only relevant merged excerpts, preserve partial coverage gaps, and are buffered until generation finishes. Citation labels map to the source file/page/section and are shown only for cited chunks. Answers with missing or invalid factual citations are retried once with stricter instructions and are never silently presented as verified. Every response identifies whether it uses document sources or general knowledge.
- Questions are logged with original and cleaned text, intent, route, decomposition decision, sub-queries, per-query top scores and coverage, final citation count, model-call status, and latency. A single focused topic skips decomposition; compound or comparison questions make one decomposition call, capped at four sub-queries. Malformed, unrelated, or excessive decomposition results fall back to the cleaned original question. Previous chat turns are not used as document evidence.
- The chat client sends only the latest user message and chat ID. The API loads the
  server-owned transcript scoped to that chat's authenticated owner, validates and
  appends the new message under a database row
  lock, and builds model context from that trusted history. Tool approvals use a separate compact decision payload;
  the server applies it to the saved pending tool call rather than accepting a
  client-resubmitted transcript.
- **Clear chat** at the top confirms before deleting the current saved transcript. Deletion is scoped to the signed-in owner and is refused while a response is running.
- Repeated message IDs are rejected, so retried requests cannot append or run the
  same user message twice. History remains in `chat_agent_sessions`; no separate
  message table is used.
- You can stop an in-progress response; the request's abort signal is forwarded to the model stream.
- The route currently uses `openai/gpt-oss-120b` and the default assistant prompt in `lib/prompts.ts`.
- `lib/llm.ts` centralizes the Groq model, optional OpenAI fallback, output-token limit, retry policy, SDK call, and LLM lifecycle logging.
- The model can call `search_docs` to reuse the existing user-scoped hybrid vector/PostgreSQL retrieval and return source IDs, `get_weather` for current conditions, and `get_recent_usage` for development metrics. It can also read and update PostgreSQL-backed demo orders using the record tools.
- The assistant gives a brief user-facing plan before tool work and adapts its next action to each result without exposing private chain-of-thought. Exact repeated tool calls are not re-executed; the prior result and a request to try another approach are returned to the model.
- Read-only tools run automatically. `update_record` is a reversible write and `refund_order` is an external-action class; both require explicit approval. The UI shows the tool name, risk class, and arguments, and supports approve, reject, or edit. Edited arguments are validated again on the server before resuming.
- Tool calls have an 8-second timeout, at most two retries for explicitly retryable failures, exponential backoff with jitter, and a 2,048-token output cap. Approved order writes instead use a 15-second database statement timeout inside the approval transaction. Writes and external actions are never automatically retried.
- The model naturally ends when the task is complete; execution also has an eight-step limit, a cumulative 200,000-token cap (including approval pauses), and a 25-second wall-clock limit. Limit stops preserve partial output and append a clear explanation.
- Groq transient failures (429, 5xx, timeouts, and selected network errors) are retried twice with backoff and jitter when the delay fits the remaining request budget. An over-budget 429 fails fast with the service-busy message even when a fallback model is configured; the retry-after value and decision are logged. Other over-budget transient failures may use the configured OpenAI fallback.
- General-mode completions use the model's final text when available. Empty responses never leave a source label without answer text: live-information questions receive a clear inability-to-provide-live-data reply, while other empty responses receive a service error. Provider failures preserve their service error.
- Invalid tool names and arguments are converted into a bounded correction result. The model gets at most two correction attempts; the second correction tells it to stop and explain the issue.
- Chat history, pending approvals, step counts, and cumulative run-token totals persist in the PostgreSQL `chat_agent_sessions` table. `DATABASE_URL` is required in production; development defaults to the local `rag_db` database. A separate lifecycle hook logs completed or cancelled assistant responses but does not write a second message table.
- If a final checkpoint fails, the response may not be saved and the route attempts to release the chat for another message. If release also fails or a process stops unexpectedly, a running session becomes recoverable on the next request after five minutes. Check history before continuing; unsaved answers and tool results cannot be recovered.
- The existing general-knowledge-fallback checkbox remains unchanged; within the selected chat path the AI SDK chooses among available tools automatically, while risky actions require a manual approval decision. Approved order updates and the resulting chat checkpoint commit in one transaction.

## Token auditing

- Before sending a request, the API route estimates input usage from the system prompt, text/reasoning/tool history, serialized tool schemas, and a 1,024-token safety reserve using the `gpt-oss-120b` tokenizer. Provider-reported usage remains authoritative.
- The effective request budget is the lowest of `MAX_INPUT_TOKENS`, `GROQ_MAX_INPUT_TOKENS` (default 7,000 to leave room under an 8,000-token Groq TPM tier), and the model context-window limit. When history exceeds the budget, the route drops the oldest complete user turns until the most recent context fits. The full transcript remains stored; only the recent suffix is sent to the model. If the latest turn alone exceeds the effective budget, it is rejected with HTTP 413.
- Responses are limited to 4096 output tokens.
- Tool results are capped before entering the model context. Older tool results are compacted while the most recent four messages are retained.
- Older turns are not summarized yet, and long-term user memory is not implemented. Those remain separate future features rather than being mixed into chat-session history.
- If added, durable memory should live in a separate user-scoped store, be explicitly editable/deletable, be retrieved only when relevant, and avoid sensitive or unnecessary facts.
- The UI and server logs include the request timestamp, latency, estimated input tokens, and provider-reported input/output usage when available. Aborted or failed requests may not have final provider usage; their logs include an estimate of any partial text output.
- The current chat UI is text-only. The route rejects non-text content rather than silently undercounting images or files.

## Structured LLM logs

The server emits one JSON object per event, correlated with a request ID. Event names include `llm.request.started`, `llm.response.completed`, `llm.response.aborted`, `llm.response.failed`, `llm.request.metrics`, and `llm.tool.call` / `llm.tool.result` / `llm.tool.error` when tools are configured.

Prompt, message, tool input/output, and response contents are redacted by default. Set `LLM_LOG_CONTENT=true` only in a controlled development environment when raw content is necessary for debugging; logs can contain sensitive user data.

The `/logs` page reads from a development-only in-memory buffer that retains the latest 500 events. Logs are cleared when the server restarts and are not available in production. The `get_recent_usage` tool reads token and latency metrics from this same buffer. Use a database or external log service if logs must persist across restarts or deployments.

## Request traces

Run `npm run db:migrate` to create the trace table, then sign in and open
`/traces`. Chat, document-answer, document-search, and MCP `search_docs`
requests retain a `request_traces` record in PostgreSQL under the authenticated
or configured user. CLI evaluation calls remain in structured logs only. The dashboard
shows each user's completed requests, p50/p95 wall-clock latency, error rate,
and estimated costs, and can sort by latency or cost. Failed and cancelled
requests are included; in-progress requests appear after their stream closes.

`request_traces` is metadata-only: it stores the question, intent, answer path,
sub-queries, chunk IDs/pages/scores, tool names/durations, token counts, stage
latencies, outcome, and estimated cost. It never stores document text, API keys,
prompts, tool arguments, or generated answers. The separate development
`LLM_LOG_CONTENT` setting continues to control raw console logging only.

Set `TRACE_MODEL_PRICES` to a JSON object keyed by `provider:model`, with
`input` and `output` rates in USD per million tokens. For example:

```env
TRACE_MODEL_PRICES={"groq:openai/gpt-oss-120b":{"input":0.0,"output":0.0}}
```

Replace the example rates with current contract prices; zeros are not actual
prices. Cost is calculated from reported per-step tokens, not invoices, and
does not account for caching or other charges. Missing rates or usage, incomplete
calls, retries, fallbacks, and truncated traces are shown as unavailable rather
than a misleading complete total.

## Day 21 chaos testing

The tool fault injector is disabled unless both `AGENT_FAULT_MODE` and a rate between `0` and `1` are set. Supported modes are `timeout`, `http-500`, and `bloated-output`. The provider injector uses `LLM_FAULT_MODE=http-500` or `rate-limit` with `LLM_FAULT_RATE`; a configured OpenAI key exercises cross-provider fallback. These switches are for controlled local tests only.

`tests/agent-chaos.test.ts` and `tests/agent-workflow.test.ts` cover deterministic tool failures, retrieval/source metadata, fixture records, multi-tool AI SDK continuation, validation, approval rejection and edits, pause/resume, step limits, and tool-result safeguards. The tests use mocks and do not call live Groq, document embeddings, or weather APIs.

## Agent evaluation

Run `npm run eval:agent` for the ten centralized scenarios. Use
`npm run eval:agent -- --trace` for calls, results, approvals, and fixture
changes, or `npm run eval:agent -- --json` for machine-readable results.
The score is passes divided by ten; blocked scenarios are reported separately
and do not count as passes. A failing scenario causes a nonzero exit.

The runner uses the existing AI SDK tools with a scripted mock model, mock
weather and document data, a fixed clock, and process-local order fixtures.
It blocks network fetches and restores the order after each approval scenario.
A1, A3, A5, A6, and A10 exercise the chat route with isolated mocked sessions
and test-only model/retrieval overrides; the other scenarios exercise the SDK
and approval components directly. It does not exercise a live model, a real
document index, or persistent order data. Document-only requests execute
`search_docs` with the grounded retrieval pipeline before answer generation.

## Validation

```bash
npm run lint
npx tsc --noEmit
npm test
```