import assert from "node:assert/strict";
import Module from "node:module";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { spawn, spawnSync } from "node:child_process";
import test, { mock } from "node:test";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { withChatTestOverrides } from "../lib/chat-test-context";
import { getDatabasePool } from "../lib/database";
import { createOrderStore, ORDER_APPROVAL_TTL_SECONDS, type OrderStore } from "../lib/order-store";
import { finishChatRun, releaseFailedChatRun } from "../lib/chat-session-store";
import { STALE_CHAT_RUN_MS } from "../lib/chat-tool-config";
import { createRetrievalTrace } from "../lib/rag/retrieval-trace";

const database = process.env.TEST_DATABASE_URL;
assert.ok(database, "TEST_DATABASE_URL must point to an isolated test database.");
assert.match(new URL(database).pathname, /^\/orders_chat_test_[a-z0-9_]+$/);
process.env.DATABASE_URL = database;
Object.assign(process.env, { NODE_ENV: "test" });

const resolver = Module as unknown as {
  _resolveFilename: (request: string, ...rest: unknown[]) => string;
};
const originalResolve = resolver._resolveFilename;
resolver._resolveFilename = function (request, ...rest) {
  return request === "server-only"
    ? path.join(process.cwd(), "tests/support/server-only.cjs")
    : originalResolve.call(this, request, ...rest);
};
let POST: typeof import("../app/api/chat/route").POST;
let GET: typeof import("../app/api/chat/route").GET;
let DELETE: typeof import("../app/api/chat/route").DELETE;
let GET_TRACES: typeof import("../app/api/traces/route").GET;
let DELETE_TRACES: typeof import("../app/api/traces/route").DELETE;

const pool = getDatabasePool();
const TEST_USER = "chat-db-test-owner";
const OTHER_USER = "chat-db-test-other";
const usage = {
  inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 5, text: 5, reasoning: 0 },
};

function modelFor(calls: Array<{ id: string; input: unknown }>) {
  return new MockLanguageModelV4({
    doStream: [{
      stream: simulateReadableStream({
        chunks: [
          { type: "stream-start" as const, warnings: [] },
          ...calls.map(({ id, input }) => ({
            type: "tool-call" as const,
            toolCallId: id,
            toolName: "update_record",
            input: JSON.stringify(input),
          })),
          { type: "finish" as const, usage, finishReason: { unified: "tool-calls" as const, raw: "tool_calls" } },
        ],
      }),
    }],
  });
}

function answerStream(text: string) {
  return {
    stream: simulateReadableStream({ chunks: [
      { type: "stream-start" as const, warnings: [] },
      { type: "text-start" as const, id: "answer" },
      { type: "text-delta" as const, id: "answer", delta: text },
      { type: "text-end" as const, id: "answer" },
      { type: "finish" as const, usage, finishReason: { unified: "stop" as const, raw: "stop" } },
    ] }),
  };
}

function answerModel(text: string) {
  return new MockLanguageModelV4({ doStream: async () => answerStream(text) });
}

async function post(
  body: unknown,
  model = modelFor([]),
  orderStore?: OrderStore,
  retrievalDelayMs = 0,
  retrievalError?: Error,
  retrievalChunks: Array<{
    chunk_id: string;
    document_id: string;
    source_file: string;
    page_number: number | null;
    section_title: string | null;
    content: string;
    token_count: number;
    similarity: number;
    hybrid_score?: number;
  }> = [],
) {
  return withChatTestOverrides({
    model,
    orderStore,
    retrieve: async ({ query }) => {
      if (retrievalDelayMs > 0) {
        await new Promise((resolve) => setTimeout(resolve, retrievalDelayMs));
      }
      if (retrievalError) throw retrievalError;
      return {
        chunks: retrievalChunks,
        trace: createRetrievalTrace({
          originalQuery: query,
          searchQuery: query,
          queryRewritten: false,
          rerankingEnabled: false,
          searchTrace: {
            vectorCandidates: retrievalChunks.map((chunk, index) => ({ rank: index + 1, chunk })),
            keywordCandidates: [],
            fusedCandidates: retrievalChunks.map((chunk, index) => ({
              ...chunk,
              hybrid_score: chunk.hybrid_score ?? 0.1,
              vector_rank: index + 1,
              keyword_rank: null,
            })),
          },
          finalChunks: retrievalChunks,
        }),
      };
    },
  }, async () => {
    const response = await POST(new Request("http://localhost/api/chat", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    }));
    return { status: response.status, body: await response.text() };
  });
}

async function cleanup() {
  await pool.query("DELETE FROM request_traces");
  await pool.query("DELETE FROM chat_agent_sessions");
  await pool.query("DELETE FROM order_approval_executions");
  await pool.query("DELETE FROM orders");
  await pool.query('DELETE FROM "user" WHERE id = ANY($1::text[])', [[TEST_USER, OTHER_USER]]);
}

async function reset() {
  await cleanup();
  await pool.query(
    `INSERT INTO "user" (id, name, email) VALUES ($1, 'Test owner', 'owner@example.test'),
      ($2, 'Other user', 'other@example.test')`,
    [TEST_USER, OTHER_USER],
  );
  await pool.query(
    `INSERT INTO orders (order_id, amount, currency, days_since_purchase, status, opened)
     VALUES ('123', 5000, 'INR', 5, 'delivered', false)`,
  );
}

async function propose(chatId: string, calls: Array<{ id: string; input: unknown }> = [{ id: "update-call", input: { record_id: "123", patch: { opened: true } } }]) {
  const response = await post({
    chatId,
    message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Update order 123 so opened is true." }] },
  }, modelFor(calls));
  assert.equal(response.status, 200, response.body);
  const result = await pool.query("SELECT pending_tool_calls, status FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
  assert.equal(result.rows[0].status, "awaiting_approval", response.body);
  return result.rows[0].pending_tool_calls as Array<{
    approvalId: string;
    toolCallId: string;
    orderSnapshot: { orderId: string; version: number; expiresAt: string };
  }>;
}

async function order() {
  return (await pool.query("SELECT status, opened, version FROM orders WHERE order_id = '123'")).rows[0];
}

test("actual chat route persists approval decisions and order updates", async (t) => {
  try {
    ({ POST, GET, DELETE } = await import("../app/api/chat/route"));
    ({ GET: GET_TRACES, DELETE: DELETE_TRACES } = await import("../app/api/traces/route"));
    const { auth } = await import("../lib/auth");
    resolver._resolveFilename = originalResolve;
    let signedInUserId: string | null = TEST_USER;
    mock.method(auth.api, "getSession", (async () =>
      signedInUserId ? { user: { id: signedInUserId } } : null) as never);
    t.afterEach(async () => {
      signedInUserId = TEST_USER;
      await cleanup();
      const { rows } = await pool.query(
        `SELECT EXISTS (SELECT 1 FROM chat_agent_sessions) AS chats,
                EXISTS (SELECT 1 FROM order_approval_executions) AS approvals,
                EXISTS (SELECT 1 FROM orders) AS orders,
                EXISTS (SELECT 1 FROM request_traces) AS traces,
                EXISTS (SELECT 1 FROM "user" WHERE id = ANY($1::text[])) AS users`,
        [[TEST_USER, OTHER_USER]],
      );
      assert.deepEqual(rows[0], { chats: false, approvals: false, orders: false, traces: false, users: false });
    });
    await t.test("request traces persist metadata, survive route restarts, and stay owner scoped", async () => {
      await reset();
      process.env.TRACE_MODEL_PRICES = JSON.stringify({
        "groq:openai/gpt-oss-120b": { input: 1, output: 2 },
      });
      try {
        const chatId = randomUUID();
        for (let index = 0; index < 5; index += 1) {
          const response = await post({
            chatId, generalMode: true,
            message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: `Question ${index}` }] },
          }, answerModel(`Answer ${index}.`), undefined, 25);
          if (response.status !== 200) {
            throw new Error(`Trace test request ${index} returned ${response.status}: ${response.body.slice(0, 500)}`);
          }
        }
        const first = await pool.query(
          `SELECT request_id, question, intent, answer_path, sub_queries,
                  chunks, tool_calls, input_tokens, output_tokens,
                  total_latency_ms, planning_latency_ms, retrieval_latency_ms,
                  model_latency_ms, outcome, estimated_cost_usd,
                  planning_model_ms, retrieval_model_ms, answer_model_ms,
                  embedding_ms, vector_search_ms, keyword_search_ms, rrf_ms,
                  reranking_ms, time_to_first_token_ms, answer_stream_ms,
                  stage_metrics
           FROM request_traces WHERE user_id = $1`,
          [TEST_USER],
        );
        assert.equal(first.rowCount, 5);
        for (const trace of first.rows) {
          assert.match(trace.question, /Question \d/);
          assert.equal(trace.outcome, "answered");
          assert.equal(Array.isArray(trace.sub_queries), true);
          assert.equal(Array.isArray(trace.chunks), true);
          assert.equal(Array.isArray(trace.tool_calls), true);
          assert.ok(Number(trace.retrieval_latency_ms) >= 20);
          assert.equal(typeof trace.stage_metrics, "object");
          assert.equal(
            trace.stage_metrics.planning?.state,
            "measured",
          );
        }
        const traceId = first.rows[0].request_id;
        const listing = await GET_TRACES(new Request("http://localhost/api/traces?sort=slowest"));
        if (listing.status !== 200) throw new Error(`Trace listing returned ${listing.status}: ${await listing.text()}`);
        const listed = await listing.json() as { summary: { total: number }; traces: unknown[] };
        assert.equal(listed.summary.total, 5);
        assert.equal(listed.traces.length, 5);
        signedInUserId = OTHER_USER;
        const forbidden = await GET_TRACES(new Request(`http://localhost/api/traces?traceId=${traceId}`));
        assert.equal(forbidden.status, 404);
        signedInUserId = null;
        assert.equal((await GET_TRACES(new Request("http://localhost/api/traces"))).status, 401);
        signedInUserId = TEST_USER;
        const detail = await GET_TRACES(new Request(`http://localhost/api/traces?traceId=${traceId}`));
        if (detail.status !== 200) throw new Error(`Trace detail returned ${detail.status}: ${await detail.text()}`);
        const detailBody = await detail.json() as { trace: { request_id: string } };
        assert.equal(detailBody.trace.request_id, traceId);
      } finally {
        delete process.env.TRACE_MODEL_PRICES;
      }
    });

    await t.test("clear traces deletes only the signed-in owner's traces", async () => {
      await reset();
      const ownerTraceId = randomUUID();
      const otherTraceId = randomUUID();
      await pool.query(
        `INSERT INTO request_traces
          (request_id, user_id, question, sub_queries, chunks, tool_calls,
           total_latency_ms, outcome, started_at, finished_at)
         VALUES
          ($1, $2, 'Owner trace', '[]'::jsonb, '[]'::jsonb, '[]'::jsonb, 10, 'answered', now(), now()),
          ($3, $4, 'Other trace', '[]'::jsonb, '[]'::jsonb, '[]'::jsonb, 10, 'answered', now(), now())`,
        [ownerTraceId, TEST_USER, otherTraceId, OTHER_USER],
      );

      signedInUserId = null;
      const unauthorized = await DELETE_TRACES(new Request("http://localhost/api/traces", { method: "DELETE" }));
      assert.equal(unauthorized.status, 401);

      signedInUserId = TEST_USER;
      const cleared = await DELETE_TRACES(new Request("http://localhost/api/traces", { method: "DELETE" }));
      assert.equal(cleared.status, 200);
      assert.deepEqual(await cleared.json(), { cleared: 1 });

      const remaining = await pool.query(
        "SELECT request_id, user_id FROM request_traces",
      );
      assert.equal(remaining.rowCount, 1);
      assert.equal(remaining.rows[0].request_id, otherTraceId);
      assert.equal(remaining.rows[0].user_id, OTHER_USER);
    });

    await t.test("successful retrieval persists chunk metadata and async retrieval duration", async () => {
      await reset();
      const chatId = randomUUID();
      const chunk = {
        chunk_id: "chunk-comparison",
        document_id: "document-js",
        source_file: "js-intro.pdf",
        page_number: 7,
        section_title: "Comparison operators",
        content: "JavaScript uses == and === for comparisons.",
        token_count: 12,
        similarity: 0.82,
        hybrid_score: 0.032,
      };
      const response = await post({
        chatId,
        generalMode: false,
        message: {
          id: randomUUID(),
          role: "user",
          parts: [{ type: "text", text: "What are JavaScript comparison operators?" }],
        },
      }, answerModel("Use == and === for comparisons [1]."), undefined, 25, undefined, [chunk]);
      assert.equal(response.status, 200, response.body);
      const trace = await pool.query(
        `SELECT chunks, retrieval_latency_ms, outcome
         FROM request_traces WHERE user_id = $1`,
        [TEST_USER],
      );
      assert.equal(trace.rowCount, 1);
      assert.equal(trace.rows[0].outcome, "answered");
      assert.ok(Number(trace.rows[0].retrieval_latency_ms) >= 20);
      assert.equal(trace.rows[0].chunks[0].chunkId, "chunk-comparison");
      assert.equal(trace.rows[0].chunks[0].pageNumber, 7);
      assert.equal(typeof trace.rows[0].chunks[0].score, "number");
    });

    await t.test("empty retrieval persists a non-negative measured duration", async () => {
      await reset();
      const chatId = randomUUID();
      const response = await post({
        chatId,
        generalMode: true,
        message: {
          id: randomUUID(),
          role: "user",
          parts: [{ type: "text", text: "A question without matching chunks" }],
        },
      }, answerModel("The answer is not in the document."), undefined, 25);
      assert.equal(response.status, 200, response.body);
      const trace = await pool.query(
        "SELECT retrieval_latency_ms, chunks, outcome FROM request_traces WHERE user_id = $1",
        [TEST_USER],
      );
      assert.equal(trace.rowCount, 1);
      assert.equal(trace.rows[0].outcome, "answered");
      assert.ok(Number(trace.rows[0].retrieval_latency_ms) >= 20);
      assert.deepEqual(trace.rows[0].chunks, []);
    });

    await t.test("retrieval errors persist a measured service-error trace", async () => {
      await reset();
      const chatId = randomUUID();
      const response = await post({
        chatId,
        generalMode: true,
        message: {
          id: randomUUID(),
          role: "user",
          parts: [{ type: "text", text: "Find the private document section" }],
        },
      }, answerModel("Must not run."), undefined, 25, new Error("private retrieval failure"));
      assert.equal(response.status, 503, response.body);
      const trace = await pool.query(
        `SELECT question, outcome, retrieval_latency_ms
         FROM request_traces WHERE user_id = $1`,
        [TEST_USER],
      );
      assert.equal(trace.rowCount, 1);
      assert.equal(trace.rows[0].outcome, "service-error");
      assert.ok(Number(trace.rows[0].retrieval_latency_ms) >= 20);
      assert.doesNotMatch(JSON.stringify(trace.rows[0]), /private retrieval failure/);
    });

    await t.test("a failed provider request stores a service-error outcome", async () => {
      await reset();
      const chatId = randomUUID();
      const providerFailure = new MockLanguageModelV4({
        doStream: async () => {
          throw Object.assign(new Error("private provider failure"), { statusCode: 500 });
        },
      });
      const response = await post({
        chatId,
        generalMode: true,
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Private question" }] },
      }, providerFailure);
      assert.equal(response.status, 200, response.body);
      const trace = await pool.query(
        "SELECT question, outcome FROM request_traces WHERE user_id = $1",
        [TEST_USER],
      );
      assert.equal(trace.rowCount, 1);
      assert.equal(trace.rows[0].question, "Private question");
      assert.equal(trace.rows[0].outcome, "service-error");
      assert.doesNotMatch(JSON.stringify(trace.rows[0]), /private provider failure/);
    });

    await t.test("authentication protects old anonymous and owner-scoped chats", async () => {
      await reset();
      const oldId = randomUUID();
      const ownerId = randomUUID();
      const unknownId = randomUUID();
      const messages = [{ id: "original", role: "user", parts: [{ type: "text", text: "Private history" }] }];
      await pool.query(
        `INSERT INTO chat_agent_sessions (chat_id, user_id, messages, status)
         VALUES ($1, NULL, $3, 'ready'), ($2, $4, $3, 'ready')`,
        [oldId, ownerId, JSON.stringify(messages), TEST_USER],
      );
      signedInUserId = null;
      for (const chatId of [oldId, ownerId, unknownId]) {
        const url = `http://localhost/api/chat?chatId=${chatId}`;
        for (const response of [
          await GET(new Request(url)),
          await DELETE(new Request(url, { method: "DELETE" })),
          await POST(new Request(url, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({
              chatId, generalMode: true,
              message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello" }] },
            }),
          })),
        ]) {
          assert.equal(response.status, 401);
          assert.deepEqual(await response.json(), { error: "Sign in to use chat." });
        }
      }
      signedInUserId = TEST_USER;
      const own = await GET(new Request(`http://localhost/api/chat?chatId=${ownerId}`));
      assert.deepEqual((await own.json() as { messages: unknown }).messages, messages);
      const legacy = await GET(new Request(`http://localhost/api/chat?chatId=${oldId}`));
      assert.deepEqual((await legacy.json() as { messages: unknown }).messages, []);
      assert.equal((await post({
        chatId: oldId, generalMode: true,
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello" }] },
      }, answerModel("Must not run."))).status, 409);
      signedInUserId = OTHER_USER;
      const other = await GET(new Request(`http://localhost/api/chat?chatId=${ownerId}`));
      assert.deepEqual((await other.json() as { messages: unknown }).messages, []);
      assert.equal((await post({
        chatId: ownerId, generalMode: true,
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello" }] },
      }, answerModel("Must not run."))).status, 409);
      const result = await pool.query(
        "SELECT chat_id, user_id, messages FROM chat_agent_sessions ORDER BY chat_id",
      );
      assert.equal(result.rowCount, 2);
      assert.deepEqual(result.rows.find((row) => row.chat_id === oldId)?.messages, messages);
      assert.deepEqual(result.rows.find((row) => row.chat_id === ownerId)?.messages, messages);
      assert.equal(result.rows.find((row) => row.chat_id === oldId)?.user_id, null);
      assert.equal(result.rows.find((row) => row.chat_id === ownerId)?.user_id, TEST_USER);
    });
    await t.test("the user turn is running before generation and the final answer is saved as ready", { timeout: 10_000 }, async () => {
      await reset();
      const chatId = randomUUID();
      const messageId = randomUUID();
      let markStarted!: () => void;
      let release!: () => void;
      const started = new Promise<void>((resolve) => { markStarted = resolve; });
      const gate = new Promise<void>((resolve) => { release = resolve; });
      const model = new MockLanguageModelV4({
        doStream: async () => {
          markStarted();
          await gate;
          return answerStream("Stored answer.");
        },
      });
      const response = post({
        chatId,
        generalMode: true,
        message: { id: messageId, role: "user", parts: [{ type: "text", text: "Hello" }] },
      }, model);
      try {
        await Promise.race([
          started,
          response.then(() => { throw new Error("The route finished before model generation."); }),
        ]);
        const running = await pool.query(
          "SELECT status, messages FROM chat_agent_sessions WHERE chat_id = $1",
          [chatId],
        );
        assert.equal(running.rows[0].status, "running");
        assert.equal(running.rows[0].messages[0].id, messageId);
      } finally {
        release();
      }
      const result = await response;
      assert.equal(result.status, 200);
      assert.match(result.body, /Stored answer\./);
      const saved = await pool.query(
        "SELECT status, messages FROM chat_agent_sessions WHERE chat_id = $1",
        [chatId],
      );
      assert.equal(saved.rows[0].status, "ready");
      assert.equal(saved.rows[0].messages[0].id, messageId);
      assert.ok(saved.rows[0].messages.some((message: { role: string; parts: Array<{ type: string; text?: string }> }) =>
        message.role === "assistant" && message.parts.some((part) =>
          part.type === "text" && part.text === "Stored answer.")));
    });

    await t.test("a failed final checkpoint releases the session for a second message", { timeout: 10_000 }, async () => {
      await reset();
      const chatId = randomUUID();
      await pool.query(`
        CREATE FUNCTION fail_final_chat_checkpoint() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
          IF OLD.status = 'running' AND NEW.status = 'ready' AND NEW.messages <> OLD.messages
          THEN RAISE EXCEPTION 'injected checkpoint failure'; END IF;
          RETURN NEW;
        END $$;
        CREATE TRIGGER fail_final_chat_checkpoint BEFORE UPDATE ON chat_agent_sessions
        FOR EACH ROW EXECUTE FUNCTION fail_final_chat_checkpoint();
      `);
      try {
        const first = await post({
          chatId,
          generalMode: true,
          message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello" }] },
        }, answerModel("First answer."));
        assert.equal(first.status, 200);
        assert.match(first.body, /First answer\./);
        assert.match(first.body, /could not be confirmed as saved/i);
        assert.doesNotMatch(first.body, /injected checkpoint failure/);
        const saved = await pool.query("SELECT status, messages FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
        assert.equal(saved.rows[0].status, "ready");
        assert.equal(saved.rows[0].messages.length, 1);
      } finally {
        await pool.query("DROP TRIGGER fail_final_chat_checkpoint ON chat_agent_sessions");
        await pool.query("DROP FUNCTION fail_final_chat_checkpoint()");
      }
      const second = await post({
        chatId,
        generalMode: true,
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello again" }] },
      }, answerModel("Second answer."));
      assert.equal(second.status, 200);
      assert.match(second.body, /Second answer\./);
      const saved = await pool.query("SELECT status, messages FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
      assert.equal(saved.rows[0].status, "ready");
      assert.match(JSON.stringify(saved.rows[0].messages), /Second answer\./);
    });

    await t.test("a stale running session recovers after five minutes and rejects late writes", { timeout: 10_000 }, async () => {
      await reset();
      const chatId = randomUUID();
      const oldMessageId = randomUUID();
      await pool.query(
        `INSERT INTO chat_agent_sessions (chat_id, messages, status, updated_at, user_id)
         VALUES ($1, $2, 'running', now() - ($3 * interval '1 millisecond'), $4)`,
        [chatId, JSON.stringify([{ id: oldMessageId, role: "user", parts: [{ type: "text", text: "Earlier question" }] }]), STALE_CHAT_RUN_MS - 10_000, TEST_USER],
      );
      const next = {
        chatId,
        generalMode: true,
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Hello again" }] },
      };
      assert.equal((await post(next, answerModel("Must not run."))).status, 409);
      await pool.query(
        "UPDATE chat_agent_sessions SET updated_at = now() - ($2 * interval '1 millisecond') WHERE chat_id = $1",
        [chatId, STALE_CHAT_RUN_MS + 1_000],
      );
      const model = new MockLanguageModelV4({
        doStream: async () => {
          await releaseFailedChatRun(chatId, TEST_USER, oldMessageId);
          await assert.rejects(finishChatRun({
            chatId, userId: TEST_USER, runMessageId: oldMessageId,
            messages: [{ id: randomUUID(), role: "assistant", parts: [{ type: "text", text: "Stale answer." }] }],
            stepCount: 1, runTokenCount: 0,
          }), /checkpoint could not be saved/);
          assert.equal((await pool.query("SELECT status FROM chat_agent_sessions WHERE chat_id = $1", [chatId])).rows[0].status, "running");
          return answerStream("Recovered answer.");
        },
      });
      const result = await post(next, model);
      assert.equal(result.status, 200);
      assert.match(result.body, /Recovered answer\./);
      const saved = await pool.query("SELECT status, messages FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
      assert.equal(saved.rows[0].status, "ready");
      assert.match(JSON.stringify(saved.rows[0].messages), /Recovered answer\./);
      assert.doesNotMatch(JSON.stringify(saved.rows[0].messages), /Stale answer\./);
    });

    await t.test("approval checkpoints a snapshot and updates exactly once", async () => {
      await reset();
      const chatId = randomUUID();
      const started = Date.now();
      const pending = await propose(chatId);
      assert.equal(pending[0].orderSnapshot.orderId, "123");
      assert.equal(pending[0].orderSnapshot.version, 0);
      const expiresAt = Date.parse(pending[0].orderSnapshot.expiresAt);
      const ttlMs = ORDER_APPROVAL_TTL_SECONDS * 1000;
      assert.ok(expiresAt >= started + ttlMs - 1000 && expiresAt <= Date.now() + ttlMs + 1000);
      assert.deepEqual(await order(), { status: "delivered", opened: false, version: 0 });
      const decision = { chatId, approvalResponses: [{ id: pending[0].approvalId, approved: true }] };
      const result = await post(decision);
      assert.equal(result.status, 200, result.body);
      const saved = await pool.query("SELECT status, messages, pending_tool_calls FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
      assert.equal(saved.rows[0].status, "ready");
      assert.deepEqual(saved.rows[0].pending_tool_calls, []);
      assert.match(JSON.stringify(saved.rows[0].messages), /output-available/);
      assert.deepEqual(await order(), { status: "delivered", opened: true, version: 1 });
      assert.equal((await post(decision)).status, 409);
      assert.equal((await order()).version, 1);
    });

    await t.test("missing and no-op updates do not request approval", async () => {
      await reset();
      const missing = await post({
        chatId: randomUUID(),
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Update demo order 999 to shipped." }] },
      });
      assert.equal(missing.status, 200, missing.body);
      assert.match(missing.body, /Order 999 was not found/);
      assert.doesNotMatch(missing.body, /tool-approval-request/);
      const noOpChat = randomUUID();
      const noOp = await post({
        chatId: noOpChat,
        message: { id: randomUUID(), role: "user", parts: [{ type: "text", text: "Update order 123 so opened is false." }] },
      }, modelFor([{ id: "noop", input: { record_id: "123", patch: { opened: false } } }]));
      assert.equal(noOp.status, 200, noOp.body);
      assert.doesNotMatch(noOp.body, /tool-approval-request/);
      assert.deepEqual(await order(), { status: "delivered", opened: false, version: 0 });
    });

    await t.test("rejection and edited target never write", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      const retarget = await post({ chatId, approvalResponses: [{
        id: pending[0].approvalId, approved: true,
        input: { record_id: "456", patch: { opened: true } },
      }] });
      assert.equal(retarget.status, 409, retarget.body);
      const rejected = await post({ chatId, approvalResponses: [{ id: pending[0].approvalId, approved: false }] });
      assert.equal(rejected.status, 200, rejected.body);
      assert.match(rejected.body, /rejected/i);
      assert.equal((await order()).version, 0);
    });

    await t.test("same-order edits execute and stale approvals do not", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      const edited = await post({ chatId, approvalResponses: [{
        id: pending[0].approvalId, approved: true,
        input: { record_id: "123", patch: { status: "shipped" } },
      }] });
      assert.equal(edited.status, 200, edited.body);
      assert.deepEqual(await order(), { status: "shipped", opened: false, version: 1 });
      await reset();
      const staleId = randomUUID();
      const stale = await propose(staleId);
      await pool.query("UPDATE orders SET status = 'shipped', version = version + 1 WHERE order_id = '123'");
      const result = await post({ chatId: staleId, approvalResponses: [{ id: stale[0].approvalId, approved: true }] });
      assert.match(result.body, /changed since approval/i);
      assert.deepEqual(await order(), { status: "shipped", opened: false, version: 1 });
    });

    await t.test("expired approval is rejected without a write", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      await pool.query(
        `UPDATE chat_agent_sessions
         SET pending_tool_calls = jsonb_set(pending_tool_calls, '{0,orderSnapshot,expiresAt}', to_jsonb($2::text))
         WHERE chat_id = $1`,
        [chatId, new Date(Date.now() - 1000).toISOString()],
      );
      const result = await post({ chatId, approvalResponses: [{ id: pending[0].approvalId, approved: true }] });
      assert.equal(result.status, 200, result.body);
      assert.match(result.body, /expired/i);
      assert.deepEqual(await order(), { status: "delivered", opened: false, version: 0 });
    });

    await t.test("multiple same-order approvals are applied within one transaction", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId, [
        { id: "first", input: { record_id: "123", patch: { opened: true } } },
        { id: "second", input: { record_id: "123", patch: { status: "shipped" } } },
      ]);
      assert.equal(pending.length, 2);
      const result = await post({
        chatId,
        approvalResponses: pending.map(({ approvalId }) => ({ id: approvalId, approved: true })),
      });
      assert.equal(result.status, 200, result.body);
      assert.deepEqual(await order(), { status: "shipped", opened: true, version: 2 });
    });

    await t.test("concurrent approvals cannot overwrite one another", async () => {
      await reset();
      const firstId = randomUUID();
      const secondId = randomUUID();
      const first = await propose(firstId);
      const second = await propose(secondId);
      const responses = await Promise.all([
        post({ chatId: firstId, approvalResponses: [{ id: first[0].approvalId, approved: true }] }),
        post({ chatId: secondId, approvalResponses: [{ id: second[0].approvalId, approved: true }] }),
      ]);
      assert.ok(responses.every((response) => response.status === 200));
      assert.equal(responses.filter((response) => /changed since approval/i.test(response.body)).length, 1);
      assert.equal((await order()).version, 1);
    });

    await t.test("interruption before checkpoint rolls back and permits a retry", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      await pool.query(`
        CREATE FUNCTION fail_approval_checkpoint() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
          IF NEW.status = 'ready' THEN RAISE EXCEPTION 'injected checkpoint failure'; END IF;
          RETURN NEW;
        END $$;
        CREATE TRIGGER fail_approval_checkpoint BEFORE UPDATE ON chat_agent_sessions
        FOR EACH ROW EXECUTE FUNCTION fail_approval_checkpoint();
      `);
      const decision = { chatId, approvalResponses: [{ id: pending[0].approvalId, approved: true }] };
      try {
        const interrupted = await post(decision);
        assert.notEqual(interrupted.status, 200);
        assert.doesNotMatch(interrupted.body, /injected checkpoint failure/);
        assert.equal((await order()).version, 0);
        const saved = await pool.query("SELECT status FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
        assert.equal(saved.rows[0].status, "awaiting_approval");
      } finally {
        await pool.query("DROP TRIGGER fail_approval_checkpoint ON chat_agent_sessions");
        await pool.query("DROP FUNCTION fail_approval_checkpoint()");
      }
      const retried = await post(decision);
      assert.equal(retried.status, 200, retried.body);
      assert.equal((await order()).version, 1);
    });

    await t.test("an execution exception after a write rolls back the transaction", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      const real = createOrderStore(pool);
      const failing: OrderStore = {
        ...real,
        async executeApprovedUpdate(input, transaction) {
          await real.executeApprovedUpdate(input, transaction);
          throw new Error("private injected failure");
        },
      };
      const decision = { chatId, approvalResponses: [{ id: pending[0].approvalId, approved: true }] };
      const response = await post(decision, modelFor([]), failing);
      assert.notEqual(response.status, 200);
      assert.doesNotMatch(response.body, /private injected failure/);
      assert.equal((await order()).version, 0);
      assert.equal((await post(decision)).status, 200);
      assert.equal((await order()).version, 1);
    });

    await t.test("approval and order persist across application processes", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      const runProcess = (approvalId?: string) => {
        const result = spawnSync(process.execPath, [
          "--import", "tsx",
          "tests/support/order-chat-process.ts",
          chatId,
          ...(approvalId ? [approvalId] : []),
        ], { env: process.env, encoding: "utf8" });
        assert.equal(result.status, 0, `${result.stdout}\n${result.stderr}`);
        const match = result.stdout.match(/RESTART_RESULT (.+)/);
        assert.ok(match, result.stdout);
        return JSON.parse(match[1]) as { ok: boolean; record: { opened: boolean } };
      };
      assert.equal(runProcess(pending[0].approvalId).record.opened, true);
      assert.equal(runProcess().record.opened, true);
      assert.equal((await order()).version, 1);
    });

    await t.test("a killed approval process rolls back and can be retried", async () => {
      await reset();
      const chatId = randomUUID();
      const pending = await propose(chatId);
      const locker = await pool.connect();
      const childDatabase = new URL(database);
      const applicationName = `approval_kill_${randomUUID().replaceAll("-", "")}`;
      childDatabase.searchParams.set("application_name", applicationName);
      let child: ReturnType<typeof spawn> | undefined;
      try {
        await locker.query("BEGIN");
        await locker.query("SELECT order_id FROM orders WHERE order_id = '123' FOR UPDATE");
        child = spawn(process.execPath, [
          "--import", "tsx",
          "tests/support/order-chat-process.ts",
          chatId,
          pending[0].approvalId,
        ], {
          env: { ...process.env, DATABASE_URL: childDatabase.toString() },
          stdio: "ignore",
        });
        const exited = new Promise<void>((resolve, reject) => {
          child!.once("exit", () => resolve());
          child!.once("error", reject);
        });
        let waiting = false;
        for (let attempt = 0; attempt < 100; attempt += 1) {
          const activity = await pool.query(
            `SELECT 1 FROM pg_stat_activity
             WHERE application_name = $1 AND wait_event_type = 'Lock'
               AND query LIKE '%FOR UPDATE%'`,
            [applicationName],
          );
          if (activity.rowCount) {
            waiting = true;
            break;
          }
          await new Promise((resolve) => setTimeout(resolve, 50));
        }
        assert.ok(waiting, "The child did not reach the locked order.");
        child.kill("SIGKILL");
        await exited;
        await locker.query("ROLLBACK");
        const session = await pool.query("SELECT status FROM chat_agent_sessions WHERE chat_id = $1", [chatId]);
        assert.equal(session.rows[0].status, "awaiting_approval");
        assert.equal((await order()).version, 0);
        const retried = await post({ chatId, approvalResponses: [{ id: pending[0].approvalId, approved: true }] });
        assert.equal(retried.status, 200, retried.body);
        assert.equal((await order()).version, 1);
      } finally {
        if (child && child.exitCode === null && child.signalCode === null) child.kill("SIGKILL");
        await locker.query("ROLLBACK");
        locker.release();
      }
    });
  } finally {
    resolver._resolveFilename = originalResolve;
    mock.restoreAll();
    await pool.end();
  }
});
