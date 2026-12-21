# Groq Streaming Chat

A Next.js chat UI powered by Groq and the AI SDK. The chat interface is available at `/ui/root`; the root route (`/`) is still the default Next.js starter page.


## confluence 
- https://vpardeshi419.atlassian.net/wiki/spaces/~5ecf824d8d2e220c254b41c2/pages/131109/Groq+Chat+Application+Implementation+Summary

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
# Optional. Enables cross-provider fallback after Groq transient failures.
OPENAI_API_KEY=your_openai_api_key
# Optional. Defaults to gpt-4.1-mini when OPENAI_API_KEY is set.
OPENAI_FALLBACK_MODEL=gpt-4.1-mini
# Optional. Defaults to 120000 input tokens.
MAX_INPUT_TOKENS=120000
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

The migration runner creates Better Auth tables and adds a nullable `user_id` to
`chat_agent_sessions`. Existing anonymous rows remain in place with `user_id = NULL`;
they remain accessible only through the existing anonymous chat-ID flow and are not
automatically claimed by a newly signed-in account. New authenticated chats are
stored under the user ID from the server-verified session. The migration deliberately
does not make `user_id` non-null.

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

## PDF ingestion

The ingestion script reads `data/javascript.pdf` by default (or `app/data/javascript.pdf` if that is where the file is stored), chunks its text by paragraph into at most 180 tokenizer-estimated tokens to fit the local MiniLM model's input limit, generates normalized 384-dimensional embeddings on the CPU, and upserts them into a local PostgreSQL database with the pgvector extension. The model is downloaded from Hugging Face on first use; embedding generation then runs locally without an API key. `GROQ_API_KEY` is only used by chat.

Add the database connection string to `.env.local`:

```env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres
```

Run the script after starting your local pgvector Docker database:

```bash
npm run ingest
# Or pass a different PDF path:
npm run ingest -- ./data/another-document.pdf
```

The script creates a `document_chunks` table if needed, plus the generated `tsv` column and its GIN index for hybrid search. Re-running it for the same PDF source updates existing chunks and removes stale trailing chunks. An empty table with an older vector dimension is updated automatically; a populated table with incompatible embeddings is left untouched and must be re-embedded or backed up and recreated before ingestion. When using local embeddings for search, generate query vectors with this same model.

## Terminal RAG query

After ingesting a PDF, prepare PostgreSQL full-text search once and ask a question against the stored chunks using hybrid vector + keyword search:

```bash
npm run setup:hybrid-search
npm run query -- "What are closures in JavaScript?"
```

The setup command adds full-text search to this app's `document_chunks` table. The SQL from the previous step uses a separate `chunks` table, so it will not enable full-text search for this app. The query script uses `GROQ_API_KEY` and `DATABASE_URL` from `.env.local`, combines the top 20 vector and keyword results with Reciprocal Rank Fusion (RRF), then prints an answer with chunk citations and retrieved sources. If no question is supplied, it defaults to `What are closures in JavaScript?`.

The same retrieval is available in the chat UI at `/ui/root`. Leave **Use PDF knowledge base** checked to answer from the ingested PDF and see the retrieved source chunks; uncheck it for regular Groq chat.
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

Use **Search indexed chunks** to inspect cosine-similarity matches, or **Ask your
documents** to run the baseline retrieval-augmented answer flow. Questions use
the same Gemini query embedding model as search, retrieve the five closest
chunks, and ask the existing Groq model to answer only from those excerpts. The
answer prompt requires citations such as `[1]` and abstention when the excerpts
do not contain an answer. Citation labels map back to the source file, page, and
section metadata; unsupported citation labels are discarded. Retrieval and
citations are scoped to the signed-in user's documents.

For a manual baseline check, upload a document with known facts and ask one
question whose answer is explicit in the document, then ask about a fact that is
absent. Confirm that the first answer cites the matching source and page, and
that the second says "I don't know based on the documents I can access." This is
a prompt-based baseline rather than a formal evaluation set; hybrid retrieval
and reranking are not included. Changing the embedding model or vector
dimensions requires re-embedding stored documents and updating the matching
database schema.

## Chat behavior

- The client uses AI SDK's UI message stream to receive Groq responses and transient request metrics.
- JavaScript-related questions are automatically routed to document retrieval; unrelated questions keep the existing general chat behavior and tools. The server detects JavaScript topics, requires sign-in for those questions, embeds the latest question with Gemini, retrieves the five closest chunks from only that account's documents, and sends just that question plus the retrieved-context prompt to Groq.
- JavaScript document answers are buffered until generation finishes so unknown citation labels can be removed before display. The response includes source metadata only for valid cited chunk IDs, and those citations are stored with the assistant message. If retrieval returns no chunks or the answer has no valid citations, the UI shows the fixed "I don't know based on the documents I can access." response. JavaScript questions are treated independently; previous chat turns are not sent as evidence.
- The chat client sends only the latest user message and chat ID. The API loads the
  server-owned transcript scoped to that chat's authenticated owner (or existing
  anonymous session), validates and appends the new message under a database row
  lock, and builds model context from that trusted history. Tool approvals use a separate compact decision payload;
  the server applies it to the saved pending tool call rather than accepting a
  client-resubmitted transcript.
- Repeated message IDs are rejected, so retried requests cannot append or run the
  same user message twice. History remains in `chat_agent_sessions`; no separate
  message table is used.
- You can stop an in-progress response; the request's abort signal is forwarded to the model stream.
- The route currently uses `openai/gpt-oss-120b` and the default assistant prompt in `lib/prompts.ts`.
- `lib/llm.ts` centralizes the Groq model, optional OpenAI fallback, output-token limit, retry policy, SDK call, and LLM lifecycle logging.
- The model can call `get_weather` for current conditions from OpenWeather and `get_recent_usage` for recent usage metrics from the current chat's development logs. It can execute up to five calls concurrently in a step.
- The assistant gives a brief user-facing plan before tool work and adapts its next action to each result without exposing private chain-of-thought. Exact repeated tool calls are not re-executed; the prior result and a request to try another approach are returned to the model.
- Tool calls have an 8-second timeout, at most two retries for explicitly retryable failures, exponential backoff with jitter, and a 2,048-token output cap. Retry, timeout, failure, and compaction decisions are logged as structured events. Refund execution is never automatically retried and remains behind the explicit approval gate.
- The model naturally ends when the task is complete; execution also has an eight-step limit, a cumulative 200,000-token cap (including approval pauses), and a 25-second wall-clock limit. Limit stops preserve partial output and append a clear explanation.
- Groq transient failures (429, 5xx, timeouts, and selected network errors) are retried twice with backoff and jitter. If `OPENAI_API_KEY` is configured, persistent transient errors fall back to the configured OpenAI model using the same normalized messages and tool schemas. Without that key, the request returns a sanitized error rather than provider internals.
- Invalid tool names and arguments are converted into a bounded correction result. The model gets at most two correction attempts; the second correction tells it to stop and explain the issue.
- Chat history, pending approvals, step counts, and cumulative run-token totals persist in the PostgreSQL `chat_agent_sessions` table. `DATABASE_URL` is required in production; development defaults to the local `rag_db` database. A separate lifecycle hook logs completed or cancelled assistant responses but does not write a second message table.

## Token auditing

- Before sending a request, the API route estimates input usage from the system prompt, text/reasoning/tool history, serialized tool schemas, and a 1,024-token safety reserve using the `gpt-oss-120b` tokenizer. Provider-reported usage remains authoritative.
- When history exceeds the budget, the route drops the oldest complete user turns until the most recent context fits. The full transcript remains stored; only the recent suffix is sent to the model. If the latest turn alone exceeds `MAX_INPUT_TOKENS`, it is rejected with HTTP 413. The configured value is capped to leave room within the model context window for the response.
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

## Day 21 chaos testing

The tool fault injector is disabled unless both `AGENT_FAULT_MODE` and a rate between `0` and `1` are set. Supported modes are `timeout`, `http-500`, and `bloated-output`. The provider injector uses `LLM_FAULT_MODE=http-500` or `rate-limit` with `LLM_FAULT_RATE`; a configured OpenAI key exercises cross-provider fallback. These switches are for controlled local tests only.

The repository did not contain a reusable Day 18 ten-task runner, so `tests/agent-chaos.test.ts` adds a deterministic ten-scenario regression set covering the existing tools, oversized results, injected failures, and both approval decisions. The tests use fake failures and do not call live model or weather APIs.

## Validation

```bash
npm run lint
npx tsc --noEmit
npm test
```