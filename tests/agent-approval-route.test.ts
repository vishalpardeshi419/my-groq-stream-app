import assert from "node:assert/strict";
import Module from "node:module";
import path from "node:path";
import test, { afterEach, before, after, mock } from "node:test";
import type { UIMessage } from "ai";
import { DatabaseError } from "pg";
import { getDatabasePool } from "../lib/database";
import { getRecord, updateRecord, installOrderFixture, snapshot } from "./support/order-fixture";
import { finishChatRun } from "../lib/chat-session-store";

type ChatPost = typeof import("../app/api/chat/route").POST;
type SessionStatus =
  | "running"
  | "ready"
  | "awaiting_approval"
  | "failed";
type SessionRow = {
  chat_id: string;
  messages: UIMessage[];
  pending_tool_calls: Array<{
    approvalId: string;
    toolCallId: string;
    toolName: string;
    input: unknown;
  }>;
  step_count: number;
  run_token_count: number;
  status: SessionStatus;
  user_id: string | null;
};
type PendingCall = {
  approvalId: string;
  toolCallId: string;
  input: { record_id: string; patch: Record<string, unknown> };
};

const CHAT_ID = "00000000-0000-4000-8000-0000000000a1";
const OWNER = "user-owner";
const OTHER_USER = "user-other";
installOrderFixture();

// "server-only" throws outside the Next.js bundler, so resolve it to an empty
// module while the real route (and lib/auth) is imported.
const moduleInternals = Module as unknown as {
  _resolveFilename: (request: string, ...rest: unknown[]) => string;
};
const originalResolveFilename = moduleInternals._resolveFilename;
let POST: ChatPost;
let GET: typeof import("../app/api/chat/route").GET;
let DELETE: typeof import("../app/api/chat/route").DELETE;
let authApi: { getSession: (...args: unknown[]) => Promise<unknown> };

before(async () => {
  moduleInternals._resolveFilename = function (request, ...rest) {
    return request === "server-only"
      ? path.join(__dirname, "support", "server-only.cjs")
      : originalResolveFilename.call(this, request, ...rest);
  };
  ({ POST, GET, DELETE } = await import("../app/api/chat/route"));
  authApi = (await import("../lib/auth")).auth.api as never;
});

after(() => {
  moduleInternals._resolveFilename = originalResolveFilename;
});

const originalRecord = (() => {
  const record = getRecord("123");
  if (!record.ok) throw new Error("Demo record 123 is required.");
  return record.record;
})();

afterEach(() => {
  mock.restoreAll();
  updateRecord("123", {
    status: originalRecord.status,
    opened: originalRecord.opened,
  });
});

function pendingSession(
  calls: PendingCall[],
  overrides: Partial<Pick<SessionRow, "status" | "user_id">> = {},
): SessionRow {
  const parts = calls.map(
    (call) =>
      ({
        type: "tool-update_record",
        toolCallId: call.toolCallId,
        state: "approval-requested",
        input: call.input,
        approval: { id: call.approvalId },
      }) as UIMessage["parts"][number],
  );
  return {
    chat_id: CHAT_ID,
    messages: [
      {
        id: "user-1",
        role: "user",
        parts: [{ type: "text", text: "Update demo order 123." }],
      },
      { id: "assistant-1", role: "assistant", parts },
    ],
    pending_tool_calls: calls.map((call) => ({
      approvalId: call.approvalId,
      toolCallId: call.toolCallId,
      toolName: "update_record",
      input: call.input,
      orderSnapshot: snapshot(),
    })),
    step_count: 2,
    run_token_count: 120,
    status: "awaiting_approval",
    user_id: OWNER,
    ...overrides,
  };
}

const shippedCall: PendingCall = {
  approvalId: "approval-shipped",
  toolCallId: "call-shipped",
  input: { record_id: "123", patch: { status: "shipped" } },
};
const openedCall: PendingCall = {
  approvalId: "approval-opened",
  toolCallId: "call-opened",
  input: { record_id: "123", patch: { opened: true } },
};

/**
 * Replaces the database pool and Better Auth session lookup with an in-memory
 * session row that enforces the same owner scoping as the real SQL
 * (`user_id IS NOT DISTINCT FROM $n`) and the `status = 'running'` guard in
 * finishChatRun.
 */
function installHarness(row: SessionRow, signedInUserId: string | null) {
  const state = { row, finishCount: 0 };
  const ownedBy = (userId: unknown, chatId: unknown) =>
    chatId === state.row.chat_id && (userId ?? null) === state.row.user_id;

  const run = async (sql: string, parameters: unknown[] = []) => {
    const statement = sql.trim();
    if (/^(BEGIN|COMMIT|ROLLBACK)$/.test(statement)) {
      return { rows: [], rowCount: 0 };
    }
    if (statement.startsWith("DELETE FROM request_traces") ||
        statement.startsWith("INSERT INTO request_traces")) {
      return { rows: [], rowCount: 1 };
    }
    if (statement.startsWith("SELECT chat_id")) {
      return ownedBy(parameters[1], parameters[0])
        ? { rows: [state.row], rowCount: 1 }
        : { rows: [], rowCount: 0 };
    }
    if (statement.startsWith("INSERT INTO chat_agent_sessions") &&
        parameters[0] === state.row.chat_id) {
      const error = new DatabaseError("duplicate key", 0, "error");
      error.code = "23505";
      error.constraint = "chat_agent_sessions_pkey";
      throw error;
    }
    if (statement.startsWith("UPDATE chat_agent_sessions")) {
      if (sql.includes("status = 'ready'")) {
        const [chatId, messages, steps, tokens, userId] = parameters;
        if (!ownedBy(userId, chatId)) return { rows: [], rowCount: 0 };
        state.finishCount += 1;
        state.row = {
          ...state.row,
          messages: JSON.parse(String(messages)) as UIMessage[],
          pending_tool_calls: [],
          step_count: Number(steps),
          run_token_count: Number(tokens),
          status: "ready",
        };
        return { rows: [], rowCount: 1 };
      }
      if (sql.includes("pending_tool_calls = $3")) {
        const [chatId, messages, pending, steps, tokens, status, userId] =
          parameters;
        if (!ownedBy(userId, chatId) || state.row.status !== "running") {
          return { rows: [], rowCount: 0 };
        }
        state.finishCount += 1;
        state.row = {
          ...state.row,
          messages: JSON.parse(String(messages)) as UIMessage[],
          pending_tool_calls: JSON.parse(String(pending)),
          step_count: Number(steps),
          run_token_count: Number(tokens),
          status: status as SessionStatus,
        };
        return { rows: [], rowCount: 1 };
      }
      const [chatId, messages, steps, tokens, userId] = parameters;
      if (!ownedBy(userId, chatId)) return { rows: [], rowCount: 0 };
      state.row = {
        ...state.row,
        messages: JSON.parse(String(messages)) as UIMessage[],
        pending_tool_calls: [],
        step_count: Number(steps),
        run_token_count: Number(tokens),
        status: "running",
      };
      return { rows: [], rowCount: 1 };
    }
    return { rows: [], rowCount: 0 };
  };

  const pool = getDatabasePool();
  const query = mock.method(pool, "query", run as never);
  const connect = mock.method(pool, "connect", (async () => ({
    query: run,
    release() {},
  })) as never);
  mock.method(authApi, "getSession", async () =>
    signedInUserId ? { user: { id: signedInUserId } } : null,
  );
  mock.method(console, "info", () => {});
  return Object.assign(state, { query, connect });
}

function post(body: unknown) {
  return POST(
    new Request("http://localhost/api/chat", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    }),
  );
}

function decision(
  call: PendingCall,
  approved: boolean,
  extra: Record<string, unknown> = {},
) {
  return {
    id: call.approvalId,
    approved,
    ...(approved ? {} : { reason: "User declined." }),
    ...extra,
  };
}

function currentRecord() {
  const record = getRecord("123");
  assert.equal(record.ok, true);
  if (!record.ok) throw new Error("unreachable");
  return record.record;
}

function toolPartState(row: SessionRow, toolCallId: string) {
  for (const message of row.messages) {
    for (const part of message.parts) {
      if ("toolCallId" in part && part.toolCallId === toolCallId) {
        return (part as { state: string }).state;
      }
    }
  }
  return undefined;
}

function lastAssistantText(row: SessionRow) {
  const message = [...row.messages]
    .reverse()
    .find((candidate) => candidate.role === "assistant");
  return (message?.parts ?? [])
    .flatMap((part) => (part.type === "text" ? [part.text] : []))
    .join("\n");
}

test("store: an approval request is checkpointed as awaiting_approval with its pending calls", async () => {
  const running = pendingSession([shippedCall, openedCall], {
    status: "running",
  });
  const state = installHarness(
    { ...running, pending_tool_calls: [] },
    OWNER,
  );

  await finishChatRun({
    chatId: CHAT_ID,
    userId: OWNER,
    runMessageId: "test-run",
    messages: running.messages,
    stepCount: 2,
    runTokenCount: 120,
    orderSnapshots: new Map([
      [shippedCall.toolCallId, snapshot()],
      [openedCall.toolCallId, snapshot()],
    ]),
  });

  assert.equal(state.row.status, "awaiting_approval");
  assert.deepEqual(
    state.row.pending_tool_calls.map(({ approvalId, toolName }) => ({
      approvalId,
      toolName,
    })),
    [
      { approvalId: "approval-shipped", toolName: "update_record" },
      { approvalId: "approval-opened", toolName: "update_record" },
    ],
  );
  assert.equal(currentRecord().status, originalRecord.status);
});

test("store: a checkpoint cannot be written for a session that is not running", async () => {
  const state = installHarness(pendingSession([shippedCall]), OWNER);

  await assert.rejects(
    finishChatRun({
      chatId: CHAT_ID,
      userId: OWNER,
      runMessageId: "test-run",
      messages: state.row.messages,
      stepCount: 2,
      runTokenCount: 120,
      orderSnapshots: new Map([[shippedCall.toolCallId, snapshot()]]),
    }),
    /checkpoint could not be saved/,
  );
});

test("route: an approved decision runs the update once, streams the result, and persists a ready checkpoint", async () => {
  const state = installHarness(pendingSession([shippedCall]), OWNER);

  const response = await post({
    chatId: CHAT_ID,
    approvalResponses: [decision(shippedCall, true)],
  });
  const body = await response.text();

  assert.equal(response.status, 200);
  assert.match(body, /Order 123 now has status shipped/);
  assert.equal(currentRecord().status, "shipped");
  assert.equal(state.finishCount, 1);
  assert.equal(state.row.status, "ready");
  assert.deepEqual(state.row.pending_tool_calls, []);
  assert.equal(toolPartState(state.row, shippedCall.toolCallId), "output-available");
  assert.match(lastAssistantText(state.row), /now has status shipped/);
});

test("route: a missing order update returns not found without a model or approval resume", async () => {
  const state = installHarness(
    {
      chat_id: CHAT_ID,
      messages: [],
      pending_tool_calls: [],
      step_count: 0,
      run_token_count: 0,
      status: "ready",
      user_id: OWNER,
    },
    OWNER,
  );
  const response = await post({
    chatId: CHAT_ID,
    message: {
      id: "missing-order-user-message",
      role: "user",
      parts: [{ type: "text", text: "Update demo order 999 to shipped." }],
    },
  });
  const body = await response.text();

  assert.equal(response.status, 200);
  assert.match(body, /Order 999 was not found/);
  assert.doesNotMatch(body, /tool-approval-request|approval-resume/);
  assert.equal(state.finishCount, 1);
  assert.equal(state.row.status, "ready");
  assert.deepEqual(state.row.pending_tool_calls, []);
  assert.match(lastAssistantText(state.row), /Order 999 was not found/);
  assert.equal(getRecord("999").ok, false);
});

test("route: a rejected decision never runs the tool and persists a denial with an answer", async () => {
  const state = installHarness(pendingSession([shippedCall]), OWNER);

  const response = await post({
    chatId: CHAT_ID,
    approvalResponses: [decision(shippedCall, false)],
  });
  const body = await response.text();

  assert.equal(response.status, 200);
  assert.match(body, /rejected/);
  assert.equal(currentRecord().status, originalRecord.status);
  assert.equal(state.row.status, "ready");
  assert.equal(toolPartState(state.row, shippedCall.toolCallId), "output-denied");
  assert.match(lastAssistantText(state.row), /not performed/);
});

test("route: replaying the same approval is rejected and does not execute the tool again", async () => {
  const state = installHarness(pendingSession([openedCall]), OWNER);
  const body = {
    chatId: CHAT_ID,
    approvalResponses: [decision(openedCall, true)],
  };

  const first = await post(body);
  await first.text();
  assert.equal(first.status, 200);
  assert.equal(currentRecord().opened, true);

  // Flip the fixture back: a second execution would set it to true again.
  updateRecord("123", { opened: false });
  const replay = await post(body);

  assert.equal(replay.status, 409);
  assert.match(
    ((await replay.json()) as { error: string }).error,
    /not waiting for tool approval/,
  );
  assert.equal(currentRecord().opened, false);
  assert.equal(state.finishCount, 1);
});

test("route: an approval ID that does not match the pending call is rejected and nothing runs", async () => {
  const state = installHarness(pendingSession([shippedCall]), OWNER);

  const response = await post({
    chatId: CHAT_ID,
    approvalResponses: [
      { id: "approval-from-another-request", approved: true },
    ],
  });

  assert.equal(response.status, 409);
  assert.equal(currentRecord().status, originalRecord.status);
  assert.equal(state.row.status, "awaiting_approval");
  assert.equal(
    toolPartState(state.row, shippedCall.toolCallId),
    "approval-requested",
  );
});

test("route: every pending action needs a decision, so a partial response executes nothing", async () => {
  const state = installHarness(pendingSession([shippedCall, openedCall]), OWNER);

  const response = await post({
    chatId: CHAT_ID,
    approvalResponses: [decision(shippedCall, true)],
  });

  assert.equal(response.status, 409);
  assert.match(
    ((await response.json()) as { error: string }).error,
    /All pending actions need an approval decision/,
  );
  assert.equal(currentRecord().status, originalRecord.status);
  assert.equal(currentRecord().opened, originalRecord.opened);
  assert.equal(state.row.status, "awaiting_approval");
});

test("route: duplicate decisions for one approval ID are rejected", async () => {
  const state = installHarness(pendingSession([shippedCall, openedCall]), OWNER);

  const response = await post({
    chatId: CHAT_ID,
    approvalResponses: [
      decision(shippedCall, true),
      decision(shippedCall, true),
    ],
  });

  assert.equal(response.status, 409);
  assert.equal(currentRecord().status, originalRecord.status);
  assert.equal(state.row.status, "awaiting_approval");
});

test("route: multiple approvals resolve independently — only the approved action executes", async () => {
  const state = installHarness(pendingSession([shippedCall, openedCall]), OWNER);

  const response = await post({
    chatId: CHAT_ID,
    approvalResponses: [
      decision(shippedCall, true),
      decision(openedCall, false),
    ],
  });
  await response.text();

  assert.equal(response.status, 200);
  assert.equal(currentRecord().status, "shipped");
  assert.equal(currentRecord().opened, originalRecord.opened);
  assert.equal(state.row.status, "ready");
  assert.equal(toolPartState(state.row, shippedCall.toolCallId), "output-available");
  assert.equal(toolPartState(state.row, openedCall.toolCallId), "output-denied");
  assert.equal(state.finishCount, 1);
});

test("route: both approvals approved executes both actions in one resume", async () => {
  const state = installHarness(pendingSession([shippedCall, openedCall]), OWNER);

  const response = await post({
    chatId: CHAT_ID,
    approvalResponses: [
      decision(shippedCall, true),
      decision(openedCall, true),
    ],
  });
  await response.text();

  assert.equal(response.status, 200);
  assert.equal(currentRecord().status, "shipped");
  assert.equal(currentRecord().opened, true);
  assert.equal(state.row.status, "ready");
});

test("route: edited arguments are revalidated and the edited values — not the proposal — are executed", async () => {
  const state = installHarness(pendingSession([shippedCall]), OWNER);

  const response = await post({
    chatId: CHAT_ID,
    approvalResponses: [
      decision(shippedCall, true, {
        input: { record_id: "123", patch: { opened: true } },
      }),
    ],
  });
  await response.text();

  assert.equal(response.status, 200);
  assert.equal(currentRecord().opened, true);
  assert.equal(currentRecord().status, originalRecord.status);
  assert.equal(state.row.status, "ready");
});

test("route: edited arguments outside the allowlist are rejected before any write", async () => {
  const state = installHarness(pendingSession([shippedCall]), OWNER);

  for (const badInput of [
    { record_id: "123", patch: { status: "deleted" } },
    { record_id: "123", patch: { amount: 1 } },
    { record_id: "123", patch: {} },
    { record_id: "123" },
  ]) {
    const response = await post({
      chatId: CHAT_ID,
      approvalResponses: [decision(shippedCall, true, { input: badInput })],
    });
    assert.equal(response.status, 409, JSON.stringify(badInput));
  }

  assert.equal(currentRecord().status, originalRecord.status);
  assert.equal(currentRecord().opened, originalRecord.opened);
  assert.equal(state.row.status, "awaiting_approval");
  assert.equal(state.finishCount, 0);
});

test("route: sessions that are not awaiting approval reject approval responses", async () => {
  for (const status of ["ready", "running", "failed"] as const) {
    installHarness(
      pendingSession([shippedCall], { status }),
      OWNER,
    );
    const response = await post({
      chatId: CHAT_ID,
      approvalResponses: [decision(shippedCall, true)],
    });
    assert.equal(response.status, 409, status);
    assert.equal(currentRecord().status, originalRecord.status, status);
    mock.restoreAll();
  }
});

test("route: a pending approval cannot be bypassed by sending a normal message", async () => {
  const state = installHarness(pendingSession([shippedCall]), OWNER);

  const response = await post({
    chatId: CHAT_ID,
    message: {
      id: "user-bypass",
      role: "user",
      parts: [
        {
          type: "text",
          text: "Please update demo order 123 and change its status to shipped.",
        },
      ],
    },
  });

  assert.equal(response.status, 409);
  assert.match(
    ((await response.json()) as { error: string }).error,
    /not ready for a new message/,
  );
  assert.equal(currentRecord().status, originalRecord.status);
  assert.equal(state.row.status, "awaiting_approval");
  assert.equal(state.row.messages.length, 2);
});

test("route: approvals are owner scoped — another user or an anonymous caller cannot resume an owner's session", async () => {
  for (const caller of [OTHER_USER, null]) {
    const state = installHarness(pendingSession([shippedCall]), caller);
    const response = await post({
      chatId: CHAT_ID,
      approvalResponses: [decision(shippedCall, true)],
    });

    assert.equal(response.status, caller ? 409 : 401, String(caller));
    assert.equal(currentRecord().status, originalRecord.status);
    assert.equal(state.row.status, "awaiting_approval");
    assert.equal(state.row.user_id, OWNER);
    mock.restoreAll();
  }
});

test("route: a signed-in user cannot resume an anonymous session", async () => {
  const state = installHarness(
    pendingSession([shippedCall], { user_id: null }),
    OWNER,
  );

  const response = await post({
    chatId: CHAT_ID,
    approvalResponses: [decision(shippedCall, true)],
  });

  assert.equal(response.status, 409);
  assert.equal(currentRecord().status, originalRecord.status);
  assert.equal(state.row.status, "awaiting_approval");
});

test("route: a signed-in owner can read their chat", async () => {
  const state = installHarness(pendingSession([shippedCall]), OWNER);
  const response = await GET(new Request(`http://localhost/api/chat?chatId=${CHAT_ID}`));
  assert.equal(response.status, 200);
  assert.deepEqual((await response.json() as { messages: UIMessage[] }).messages, state.row.messages);
});

test("route: signing in does not claim an old anonymous chat", async () => {
  const state = installHarness(pendingSession([], { user_id: null, status: "ready" }), OWNER);
  const original = structuredClone(state.row);
  const read = await GET(new Request(`http://localhost/api/chat?chatId=${CHAT_ID}`));
  assert.equal(read.status, 200);
  assert.deepEqual((await read.json() as { messages: UIMessage[] }).messages, []);
  const response = await post({
    chatId: CHAT_ID,
    generalMode: true,
    message: { id: "m1", role: "user", parts: [{ type: "text", text: "Hello" }] },
  });
  assert.equal(response.status, 409);
  assert.deepEqual(state.row, original);
});

test("route: anonymous requests cannot read, change, delete, or approve any chat", async () => {
  const anonymousChat = pendingSession([], { user_id: null, status: "ready" });
  anonymousChat.messages = [{
    id: "original-message",
    role: "user",
    parts: [{ type: "text", text: "Original anonymous message." }],
  }];
  const state = installHarness(anonymousChat, null);
  const original = structuredClone(state.row);
  for (const chatId of [CHAT_ID, "00000000-0000-4000-8000-0000000000a2"]) {
    for (const cookie of ["", "invalid=session", "invalid=tampered"]) {
      const headers = { cookie, "content-type": "application/json" };
      const url = `http://localhost/api/chat?chatId=${chatId}`;
      const bodies = [
        { chatId, message: { id: "m1", role: "user", parts: [{ type: "text", text: "Hello" }] } },
        { chatId, approvalResponses: [decision(shippedCall, true)] },
      ];
      const responses = [
        await GET(new Request(url, { headers })),
        await DELETE(new Request(url, { method: "DELETE", headers })),
        ...await Promise.all(bodies.map((body) => POST(new Request(url, {
          method: "POST", headers, body: JSON.stringify(body),
        })))),
      ];
      for (const response of responses) {
        assert.equal(response.status, 401);
        assert.deepEqual(await response.json(), { error: "Sign in to use chat." });
      }
    }
  }
  assert.deepEqual(state.row, original);
  assert.equal(state.query.mock.calls.length, 0);
  assert.equal(state.connect.mock.calls.length, 0);
});

test("route: another owner cannot read or continue a signed-in user's chat ID", async () => {
  const state = installHarness(pendingSession([shippedCall]), OTHER_USER);
  const read = await GET(new Request(`http://localhost/api/chat?chatId=${CHAT_ID}`));
  assert.equal(read.status, 200);
  const restored = await read.json() as { messages: UIMessage[] };
  assert.deepEqual(restored.messages, []);

  const response = await post({
    chatId: CHAT_ID,
    generalMode: true,
    message: {
      id: "other-user-message",
      role: "user",
      parts: [{ type: "text", text: "Hello" }],
    },
  });
  assert.equal(response.status, 409);
  assert.match(JSON.stringify(await response.json()), /unable to start the chat session/i);
  assert.equal(state.row.user_id, OWNER);
  assert.equal(state.row.messages.some((message) => message.id === "other-user-message"), false);
});

test("route: missing and malformed chat IDs are rejected before authentication", async () => {
  const session = mock.method(authApi, "getSession", async () => null);
  for (const chatId of [undefined, "not-a-uuid"]) {
    const body = {
      ...(chatId === undefined ? {} : { chatId }),
      message: { id: "message", role: "user", parts: [{ type: "text", text: "Hello" }] },
    };
    const postResponse = await post(body);
    assert.equal(postResponse.status, 400);
    assert.match(JSON.stringify(await postResponse.json()), /valid chatId/);

    const url = chatId === undefined
      ? "http://localhost/api/chat"
      : `http://localhost/api/chat?chatId=${chatId}`;
    for (const handler of [GET, DELETE]) {
      const response = await handler(new Request(url));
      assert.equal(response.status, 400);
      assert.match(JSON.stringify(await response.json()), /valid chatId/);
    }
  }
  assert.equal(session.mock.calls.length, 0);
});

test("route: a valid unknown chat ID returns an empty history", async () => {
  installHarness(pendingSession([shippedCall]), OWNER);
  const response = await GET(new Request(
    "http://localhost/api/chat?chatId=00000000-0000-4000-8000-0000000000a2",
  ));
  assert.equal(response.status, 200);
  const result = await response.json() as { messages: UIMessage[]; status: string };
  assert.deepEqual(result.messages, []);
  assert.equal(result.status, "ready");
});

test("route: old anonymous approvals cannot be resumed", async () => {
  const state = installHarness(
    pendingSession([shippedCall], { user_id: null }),
    null,
  );

  const response = await post({
    chatId: CHAT_ID,
    approvalResponses: [decision(shippedCall, true)],
  });
  assert.equal(response.status, 401);
  assert.equal(currentRecord().status, originalRecord.status);
  assert.equal(state.row.status, "awaiting_approval");
});

test("route: malformed approval requests are rejected with 400 before touching the session", async () => {
  const state = installHarness(pendingSession([shippedCall]), OWNER);
  const approval = decision(shippedCall, true);
  const message = {
    id: "m1",
    role: "user",
    parts: [{ type: "text", text: "hi" }],
  };
  const invalidBodies: Array<[string, unknown]> = [
    ["empty array", { chatId: CHAT_ID, approvalResponses: [] }],
    [
      "more than ten decisions",
      {
        chatId: CHAT_ID,
        approvalResponses: Array.from({ length: 11 }, (_, index) => ({
          id: `approval-${index}`,
          approved: true,
        })),
      },
    ],
    [
      "message and approvals together",
      { chatId: CHAT_ID, message, approvalResponses: [approval] },
    ],
    ["neither message nor approvals", { chatId: CHAT_ID }],
    ["non-uuid chatId", { chatId: "not-a-uuid", approvalResponses: [approval] }],
    [
      "non-boolean decision",
      { chatId: CHAT_ID, approvalResponses: [{ id: "x", approved: "yes" }] },
    ],
    [
      "unknown decision field",
      {
        chatId: CHAT_ID,
        approvalResponses: [{ ...approval, executeAnyway: true }],
      },
    ],
    [
      "unknown top-level field",
      { chatId: CHAT_ID, approvalResponses: [approval], userId: OTHER_USER },
    ],
  ];

  for (const [label, body] of invalidBodies) {
    const response = await post(body);
    assert.equal(response.status, 400, label);
  }

  assert.equal(currentRecord().status, originalRecord.status);
  assert.equal(state.row.status, "awaiting_approval");
  assert.equal(state.finishCount, 0);
});

test("route: a non-JSON body is rejected with 400", async () => {
  installHarness(pendingSession([shippedCall]), OWNER);
  const response = await POST(
    new Request("http://localhost/api/chat", {
      method: "POST",
      body: "{not json",
    }),
  );
  assert.equal(response.status, 400);
});
