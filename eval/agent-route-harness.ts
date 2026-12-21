import assert from "node:assert/strict";
import Module from "node:module";
import path from "node:path";
import { mock } from "node:test";
import type { LanguageModel, UIMessage } from "ai";
import type { HybridRankedChunk } from "../lib/rag/hybrid-search";
import type { RagSearchChunk } from "../lib/rag/search";
import { createRetrievalTrace } from "../lib/rag/retrieval-trace";
import { getChatTestOverrides, withChatTestOverrides } from "../lib/chat-test-context";
import { getDatabasePool } from "../lib/database";
import { STALE_CHAT_RUN_MS } from "../lib/chat-tool-config";

type SessionRow = {
  chat_id: string;
  user_id: string | null;
  messages: UIMessage[];
  pending_tool_calls: unknown[];
  step_count: number;
  run_token_count: number;
  status: string;
  updated_at: number;
};

const CHAT_ID = "00000000-0000-4000-8000-000000000001";

export async function runChatRoute(input: {
  question: string;
  model?: LanguageModel;
  chunks?: HybridRankedChunk<RagSearchChunk>[];
  generalMode?: boolean;
  retrievalError?: Error;
  expectedStatus?: number;
  signal?: AbortSignal;
  maxRunWallClockMs?: number;
  followUpQuestion?: string;
  followUpRunningAgeMs?: number;
  initialRunningAgeMs?: number;
  databaseFailure?: (write: {
    phase: "begin" | "checkpoint" | "release";
    messages: UIMessage[];
  }) => Error | undefined;
}) {
  const moduleInternals = Module as unknown as {
    _resolveFilename: (request: string, ...rest: unknown[]) => string;
  };
  const originalResolve = moduleInternals._resolveFilename;
  moduleInternals._resolveFilename = function (request, ...rest) {
    return request === "server-only"
      ? path.join(process.cwd(), "tests/support/server-only.cjs")
      : originalResolve.call(this, request, ...rest);
  };
  let POST: typeof import("../app/api/chat/route").POST;
  let auth: typeof import("../lib/auth").auth;
  try {
    ({ POST } = await import("../app/api/chat/route"));
    ({ auth } = await import("../lib/auth"));
  } finally {
    moduleInternals._resolveFilename = originalResolve;
  }

  const userId = "evaluation-user";
  let row: SessionRow | undefined = input.initialRunningAgeMs === undefined
    ? undefined
    : {
        chat_id: CHAT_ID,
        user_id: userId,
        messages: [{ id: "stale-message", role: "user", parts: [{ type: "text", text: "Earlier question" }] }],
        pending_tool_calls: [],
        step_count: 0,
        run_token_count: 0,
        status: "running",
        updated_at: Date.now() - input.initialRunningAgeMs,
      };
  const runQuery = async (sql: string, params: unknown[] = []) => {
    const statement = sql.trim();
    if (statement.startsWith("DELETE FROM request_traces") ||
        statement.startsWith("INSERT INTO request_traces")) {
      return { rows: [], rowCount: 1 };
    }
    if (/^(BEGIN|COMMIT|ROLLBACK)$/.test(statement)) return { rows: [], rowCount: 0 };
    if (statement.startsWith("SELECT chat_id")) {
      assert.match(statement, /updated_at < now\(\) - \(\$3 \* interval '1 millisecond'\)/);
      assert.equal(params[2], STALE_CHAT_RUN_MS);
      return row && params[0] === row.chat_id && (params[1] ?? null) === row.user_id
        ? { rows: [{ ...row, stale_running: row.status === "running" &&
            Date.now() - row.updated_at > STALE_CHAT_RUN_MS }], rowCount: 1 }
        : { rows: [], rowCount: 0 };
    }
    if (statement.startsWith("INSERT INTO chat_agent_sessions")) {
      const error = input.databaseFailure?.({
        phase: "begin",
        messages: JSON.parse(String(params[2])),
      });
      if (error) throw error;
      row = {
        chat_id: String(params[0]),
        user_id: params[1] === null ? null : String(params[1]),
        messages: JSON.parse(String(params[2])),
        pending_tool_calls: [],
        step_count: Number(params[3]),
        run_token_count: Number(params[4]),
        status: "running",
        updated_at: Date.now(),
      };
      return { rows: [], rowCount: 1 };
    }
    if (statement.startsWith("UPDATE chat_agent_sessions") && row) {
      if (sql.includes("SET status = 'ready'")) {
        assert.match(statement, /messages->-1->>'id' = \$3/);
        const error = input.databaseFailure?.({ phase: "release", messages: row.messages });
        if (error) throw error;
        if (row.status !== "running" || params[0] !== row.chat_id ||
            (params[1] ?? null) !== row.user_id || row.messages.at(-1)?.id !== params[2]) {
          return { rows: [], rowCount: 0 };
        }
        row = { ...row, status: "ready", updated_at: Date.now() };
        return { rows: [], rowCount: 1 };
      }
      if (sql.includes("pending_tool_calls = $3")) {
        assert.match(statement, /messages->-1->>'id' = \$8/);
        const error = input.databaseFailure?.({
          phase: "checkpoint",
          messages: JSON.parse(String(params[1])),
        });
        if (error) throw error;
        if (row.status !== "running" || params[0] !== row.chat_id ||
            (params[6] ?? null) !== row.user_id || row.messages.at(-1)?.id !== params[7]) {
          return { rows: [], rowCount: 0 };
        }
        row = {
          ...row,
          messages: JSON.parse(String(params[1])),
          pending_tool_calls: JSON.parse(String(params[2])),
          step_count: Number(params[3]),
          run_token_count: Number(params[4]),
          status: String(params[5]),
          updated_at: Date.now(),
        };
        return { rows: [], rowCount: 1 };
      }
      const error = input.databaseFailure?.({
        phase: "begin",
        messages: JSON.parse(String(params[1])),
      });
      if (error) throw error;
      row = {
        ...row,
        messages: JSON.parse(String(params[1])),
        pending_tool_calls: [],
        step_count: Number(params[2]),
        run_token_count: Number(params[3]),
        status: "running",
        updated_at: Date.now(),
      };
      return { rows: [], rowCount: 1 };
    }
    throw new Error("Unexpected query in isolated chat session.");
  };
  const pool = getDatabasePool();
  const logs: Array<Record<string, unknown>> = [];
  mock.method(console, "info", (...args: unknown[]) => {
    if (typeof args[0] !== "string") return;
    const entry: unknown = JSON.parse(args[0]);
    if (entry && typeof entry === "object" && !Array.isArray(entry)) {
      logs.push(entry as Record<string, unknown>);
    }
  });
  mock.method(pool, "query", runQuery as never);
  mock.method(pool, "connect", (async () => ({ query: runQuery, release() {} })) as never);
  mock.method(auth.api, "getSession", (async () =>
    userId ? { user: { id: userId } } : null) as never);

  const retrievals: Array<{ userId: string; query: string; topK: number }> = [];
  const documentToolResults: Array<{
    tool: "search_docs";
    input: { query: string; top_k: number };
    output: unknown;
  }> = [];
  const orderStore = getChatTestOverrides()?.orderStore;
  try {
    return await withChatTestOverrides({
      model: input.model,
      orderStore,
      maxRunWallClockMs: input.maxRunWallClockMs,
      onDocumentToolResult: (event) => documentToolResults.push(event),
      retrieve: async (request) => {
        retrievals.push({ userId: request.userId, query: request.query, topK: request.topK });
        if (input.retrievalError) throw input.retrievalError;
        const chunks = input.chunks ?? [];
        return {
          chunks,
          trace: createRetrievalTrace({
            originalQuery: request.query,
            searchQuery: request.query,
            queryRewritten: false,
            rerankingEnabled: false,
            searchTrace: { vectorCandidates: [], keywordCandidates: [], fusedCandidates: [] },
            finalChunks: chunks,
          }),
        };
      },
    }, async () => {
      const request = async (question: string, messageId: string, expectedStatus: number) => {
        const response = await POST(new Request("http://localhost/api/chat", {
          method: "POST",
          headers: { "content-type": "application/json" },
          signal: input.signal,
          body: JSON.stringify({
            chatId: CHAT_ID,
            generalMode: input.generalMode === true,
            message: {
              id: messageId,
              role: "user",
              parts: [{ type: "text", text: question }],
            },
          }),
        }));
        const body = await response.text();
        assert.equal(response.status, expectedStatus, body);
        const events: Array<Record<string, unknown>> = [];
        if (response.status === 200) {
          for (const line of body.split("\n")) {
            if (!line.startsWith("data: ")) continue;
            const payload = line.slice(6);
            if (payload === "[DONE]") continue;
            const event: unknown = JSON.parse(payload);
            assert.ok(event && typeof event === "object" && !Array.isArray(event));
            events.push(event as Record<string, unknown>);
          }
          assert.ok(row, "The chat route did not persist a session.");
        }
        return { events, row: row && structuredClone(row), body };
      };
      const first = await request(input.question, "evaluation-message", input.expectedStatus ?? 200);
      if (row && row.status === "running" && input.followUpRunningAgeMs !== undefined) {
        row.updated_at = Date.now() - input.followUpRunningAgeMs;
      }
      const followUp = input.followUpQuestion
        ? await request(input.followUpQuestion, "follow-up-message", 200)
        : undefined;
      return { ...first, followUp, retrievals, logs, documentToolResults };
    });
  } finally {
    mock.restoreAll();
  }
}
