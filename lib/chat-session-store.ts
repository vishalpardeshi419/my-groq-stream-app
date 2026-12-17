import { isDeepStrictEqual } from "node:util";
import type { UIMessage } from "ai";
import { type PoolClient, type QueryResultRow } from "pg";
import { getDatabasePool } from "@/lib/database";
import { getChatTestOverrides } from "@/lib/chat-test-context";
import { withOrderDatabase } from "@/lib/agent-tools";
import { createOrderStore, type DemoOrderUpdate, type OrderApprovalSnapshot } from "@/lib/order-store";
import { STALE_CHAT_RUN_MS } from "@/lib/chat-tool-config";

export type PendingToolCall = {
  approvalId: string;
  toolCallId: string;
  toolName: string;
  input: unknown;
  orderSnapshot?: OrderApprovalSnapshot;
};

export type ChatSession = {
  chatId: string;
  messages: UIMessage[];
  pendingToolCalls: PendingToolCall[];
  stepCount: number;
  runTokenCount: number;
  status: "running" | "ready" | "awaiting_approval" | "failed";
};

type ChatSessionRow = QueryResultRow & {
  chat_id: string;
  messages: UIMessage[];
  pending_tool_calls: PendingToolCall[];
  step_count: number;
  run_token_count: number;
  status: ChatSession["status"];
  user_id: string | null;
  stale_running?: boolean;
};

type SessionTransition = {
  messages: UIMessage[];
  stepCount: number;
  runTokenCount: number;
  pendingToolCalls?: PendingToolCall[];
};

export type ApprovalResponse = {
  id: string;
  approved: boolean;
  reason?: string;
  input?: unknown;
};

export type SessionTransitionRequest =
  | { type: "message"; message: UIMessage }
  | { type: "approval"; approvalResponses: ApprovalResponse[] };

type ToolInputValidator = (toolName: string, input: unknown) => unknown;
type ChatToolPart = Extract<
  UIMessage["parts"][number],
  { type: `tool-${string}` }
>;

export class DuplicateChatRequestError extends Error {
  constructor() {
    super("This chat request has already been accepted.");
    this.name = "DuplicateChatRequestError";
  }
}

export class ChatSessionRunningError extends Error {
  constructor() {
    super("A response is still running for this chat.");
    this.name = "ChatSessionRunningError";
  }
}

function getPendingToolCalls(
  messages: UIMessage[],
  orderSnapshots: ReadonlyMap<string, OrderApprovalSnapshot>,
): PendingToolCall[] {
  const pending: PendingToolCall[] = [];

  for (const message of messages) {
    if (message.role !== "assistant") continue;

    for (const part of message.parts) {
      if (
        isToolPart(part) &&
        part.state === "approval-requested" &&
        "input" in part &&
        "approval" in part &&
        part.approval
      ) {
        const toolName = part.type.slice("tool-".length);
        const orderSnapshot = orderSnapshots.get(part.toolCallId);
        if (toolName === "update_record" && !orderSnapshot) {
          throw new Error("The order approval snapshot is missing.");
        }
        pending.push({
          approvalId: part.approval.id,
          toolCallId: part.toolCallId,
          toolName,
          input: part.input,
          ...(orderSnapshot ? { orderSnapshot } : {}),
        });
      }
    }
  }

  return pending;
}

function isToolPart(part: UIMessage["parts"][number]): part is ChatToolPart {
  return part.type.startsWith("tool-") && "toolCallId" in part;
}

function isPersistedJsonEqual(left: unknown, right: unknown): boolean {
  const normalize = (value: unknown) => {
    const serialized = JSON.stringify(value);
    return serialized === undefined ? undefined : JSON.parse(serialized);
  };

  return isDeepStrictEqual(normalize(left), normalize(right));
}

function findToolPart(
  messages: UIMessage[],
  toolCallId: string,
): { messageIndex: number; partIndex: number; part: ChatToolPart } | undefined {
  for (let messageIndex = 0; messageIndex < messages.length; messageIndex += 1) {
    const message = messages[messageIndex];
    if (message.role !== "assistant") continue;

    const partIndex = message.parts.findIndex(
      (part) => isToolPart(part) && part.toolCallId === toolCallId,
    );
    if (partIndex !== -1) {
      const part = message.parts[partIndex];
      if (!isToolPart(part)) continue;
      return {
        messageIndex,
        partIndex,
        part,
      };
    }
  }
}

function expectUserMessage(message: UIMessage) {
  if (message.role !== "user" || message.parts.length === 0) {
    throw new Error("A new chat must start with one user message.");
  }
}

function prepareMessageTransition(
  session: Pick<ChatSession, "messages" | "pendingToolCalls" | "stepCount" | "runTokenCount" | "status"> | null,
  message: UIMessage,
  staleNonActionableCalls: Array<{ call: PendingToolCall; output: unknown }>,
): SessionTransition {
  expectUserMessage(message);

  if (!session) {
    return { messages: [message], stepCount: 0, runTokenCount: 0 };
  }

  const existingMessage = session.messages.find(
    (savedMessage) => savedMessage.id === message.id,
  );
  if (existingMessage) {
    if (isPersistedJsonEqual(existingMessage, message)) {
      throw new DuplicateChatRequestError();
    }
    throw new Error("The message ID conflicts with saved chat history.");
  }

  if (session.status === "running") {
    throw new Error("This chat session is already processing a request.");
  }
  if (session.status === "awaiting_approval") {
    const pendingToolCalls =
      "pendingToolCalls" in session
        ? session.pendingToolCalls
        : [];
    if (
      pendingToolCalls.length === 0 ||
      staleNonActionableCalls.length !== pendingToolCalls.length
    ) {
      throw new Error("This chat session is not ready for a new message.");
    }

    const sanitizedMessages = structuredClone(session.messages);
    for (const { call: staleCall, output } of staleNonActionableCalls) {
      for (const savedMessage of sanitizedMessages) {
        if (savedMessage.role !== "assistant") continue;
        for (let partIndex = 0; partIndex < savedMessage.parts.length; partIndex += 1) {
          const part = savedMessage.parts[partIndex];
          if (
            isToolPart(part) &&
            part.toolCallId === staleCall.toolCallId &&
            part.state === "approval-requested"
          ) {
            savedMessage.parts[partIndex] = {
              type: part.type,
              toolCallId: part.toolCallId,
              state: "output-available",
              input: part.input,
              output,
            };
          }
        }
      }
    }

    return {
      messages: [...sanitizedMessages, message],
      stepCount: 0,
      runTokenCount: 0,
    };
  }
  if (session.status !== "ready") {
    throw new Error("This chat session is not ready for a new message.");
  }

  return {
    messages: [...session.messages, message],
    stepCount: 0,
    runTokenCount: 0,
  };
}

function prepareApprovalTransition(
  session: Pick<
    ChatSession,
    "messages" | "pendingToolCalls" | "stepCount" | "runTokenCount" | "status"
  > | null,
  approvalResponses: ApprovalResponse[],
  validateToolInput: ToolInputValidator,
): SessionTransition {
  if (
    !session ||
    session.status !== "awaiting_approval" ||
    session.pendingToolCalls.length === 0
  ) {
    throw new Error("This chat session is not waiting for tool approval.");
  }
  if (
    approvalResponses.length !== session.pendingToolCalls.length ||
    new Set(approvalResponses.map((response) => response.id)).size !==
      approvalResponses.length
  ) {
    throw new Error("All pending actions need an approval decision.");
  }

  const expectedMessages = structuredClone(session.messages);
  for (const pendingToolCall of session.pendingToolCalls) {
    const response = approvalResponses.find(
      (candidate) => candidate.id === pendingToolCall.approvalId,
    );
    const storedPart = findToolPart(expectedMessages, pendingToolCall.toolCallId);
    const storedApproval =
      storedPart && "approval" in storedPart.part
        ? storedPart.part.approval
        : undefined;

    if (
      !response ||
      !storedPart ||
      storedPart.part.state !== "approval-requested" ||
      !storedApproval ||
      storedApproval.id !== pendingToolCall.approvalId
    ) {
      throw new Error("The tool approval response does not match the pending action.");
    }

    const validatedInput = validateToolInput(
      pendingToolCall.toolName,
      response.input === undefined ? pendingToolCall.input : response.input,
    );
    if (pendingToolCall.toolName === "update_record" && response.approved) {
      const snapshot = pendingToolCall.orderSnapshot;
      if (!snapshot || typeof snapshot.orderId !== "string" ||
          !Number.isSafeInteger(snapshot.version) || snapshot.version < 0 ||
          typeof snapshot.expiresAt !== "string" || !Number.isFinite(Date.parse(snapshot.expiresAt)) ||
          !validatedInput || typeof validatedInput !== "object" ||
          !("record_id" in validatedInput) || validatedInput.record_id !== snapshot.orderId) {
        throw new Error("This order approval is no longer valid. Reject it and request a new approval.");
      }
    }
    const expectedPart = {
      ...storedPart.part,
      input: validatedInput,
      state: "approval-responded" as const,
      approval: {
        ...storedApproval,
        approved: response.approved,
        ...(response.reason ? { reason: response.reason } : {}),
      },
    };

    expectedMessages[storedPart.messageIndex].parts[storedPart.partIndex] =
      expectedPart;
  }

  return {
    messages: expectedMessages,
    stepCount: session.stepCount,
    runTokenCount: session.runTokenCount,
    pendingToolCalls: session.pendingToolCalls,
  };
}

export function prepareSessionTransition(
  session: Pick<
    ChatSession,
    "messages" | "pendingToolCalls" | "stepCount" | "runTokenCount" | "status"
  > | null,
  request: SessionTransitionRequest,
  validateToolInput: ToolInputValidator,
  staleNonActionableCalls: Array<{ call: PendingToolCall; output: unknown }> = [],
): SessionTransition {
  return request.type === "message"
    ? prepareMessageTransition(session, request.message, staleNonActionableCalls)
    : prepareApprovalTransition(
        session,
        request.approvalResponses,
        validateToolInput,
      );
}

export async function prepareSessionTransitionWithStore(
  session: Pick<ChatSession, "messages" | "pendingToolCalls" | "stepCount" | "runTokenCount" | "status"> | null,
  request: SessionTransitionRequest,
  validateToolInput: ToolInputValidator,
  transaction?: PoolClient,
): Promise<SessionTransition> {
  const stale: Array<{ call: PendingToolCall; output: unknown }> = [];
  if (request.type === "message" && session?.status === "awaiting_approval") {
    const store = getChatTestOverrides()?.orderStore ?? createOrderStore();
    for (const call of session.pendingToolCalls) {
      if (call.toolName !== "update_record" || !call.input || typeof call.input !== "object") continue;
      const input = call.input as { record_id?: unknown; patch?: unknown };
      if (typeof input.record_id !== "string" || !input.patch || typeof input.patch !== "object") continue;
      const output = await withOrderDatabase(() =>
        store.checkUpdate(input.record_id as string, input.patch as DemoOrderUpdate, transaction),
      );
      if (!output.ok) {
        stale.push({ call, output: { ok: false, error: output.error } });
      } else if (!("approvalRequired" in output)) {
        stale.push({ call, output });
      }
    }
  }
  return prepareSessionTransition(session, request, validateToolInput, stale);
}

function toChatSession(row: ChatSessionRow): ChatSession {
  return {
    chatId: row.chat_id,
    messages: row.messages,
    pendingToolCalls: row.pending_tool_calls,
    stepCount: row.step_count,
    runTokenCount: row.run_token_count,
    status: row.status === "running" && row.stale_running ? "ready" : row.status,
  };
}

export async function getChatSession(chatId: string, userId: string | null) {
  const result = await getDatabasePool().query<ChatSessionRow>(
    `SELECT chat_id, messages, pending_tool_calls, step_count, run_token_count, status, user_id,
            (status = 'running' AND updated_at < now() - ($3 * interval '1 millisecond')) AS stale_running
     FROM chat_agent_sessions
     WHERE chat_id = $1 AND user_id IS NOT DISTINCT FROM $2`,
    [chatId, userId, STALE_CHAT_RUN_MS],
  );

  return result.rows[0] ? toChatSession(result.rows[0]) : null;
}

export async function deleteChatSession(
  chatId: string,
  userId: string | null,
) {
  const client = await getDatabasePool().connect();

  try {
    await client.query("BEGIN");
    const result = await client.query<{ status: ChatSession["status"] }>(
      `SELECT status
       FROM chat_agent_sessions
       WHERE chat_id = $1 AND user_id IS NOT DISTINCT FROM $2
       FOR UPDATE`,
      [chatId, userId],
    );
    const session = result.rows[0];

    if (session?.status === "running") {
      throw new ChatSessionRunningError();
    }

    if (session) {
      await client.query(
        `DELETE FROM chat_agent_sessions
         WHERE chat_id = $1 AND user_id IS NOT DISTINCT FROM $2`,
        [chatId, userId],
      );
    }

    await client.query("COMMIT");
  } catch (error) {
    await client.query("ROLLBACK");
    throw error;
  } finally {
    client.release();
  }
}

export async function beginChatRun<T, A = never>(
  chatId: string,
  userId: string | null,
  request: SessionTransitionRequest,
  validateToolInput: ToolInputValidator,
  validateTransition: (transition: SessionTransition) => Promise<T> | T,
  completeApproval?: (
    transition: SessionTransition,
    validation: T,
    client: PoolClient,
  ) => Promise<{ messages: UIMessage[]; result: A }>,
) {
  const client = await getDatabasePool().connect();

  try {
    await client.query("BEGIN");
    const result = await client.query<ChatSessionRow>(
      `SELECT chat_id, messages, pending_tool_calls, step_count, run_token_count, status, user_id,
              (status = 'running' AND updated_at < now() - ($3 * interval '1 millisecond')) AS stale_running
       FROM chat_agent_sessions
       WHERE chat_id = $1 AND user_id IS NOT DISTINCT FROM $2
       FOR UPDATE`,
      [chatId, userId, STALE_CHAT_RUN_MS],
    );
    const existing = result.rows[0] ? toChatSession(result.rows[0]) : null;
    const transition = await prepareSessionTransitionWithStore(
      existing,
      request,
      validateToolInput,
      client,
    );
    const validationResult = await validateTransition(transition);

    let approvalResult: A | undefined;
    if (request.type === "approval" && completeApproval && existing) {
      await client.query("SET LOCAL statement_timeout = '15s'");
      const completed = await completeApproval(transition, validationResult, client);
      approvalResult = completed.result;
      const saved = await client.query(
        `UPDATE chat_agent_sessions
         SET messages = $2, pending_tool_calls = '[]'::jsonb,
             step_count = $3, run_token_count = $4,
             status = 'ready', updated_at = now()
         WHERE chat_id = $1 AND user_id IS NOT DISTINCT FROM $5`,
        [chatId, JSON.stringify(completed.messages), transition.stepCount, transition.runTokenCount, userId],
      );
      if (saved.rowCount !== 1) throw new Error("The chat checkpoint could not be saved.");
    } else if (existing) {
      await client.query(
        `UPDATE chat_agent_sessions
         SET messages = $2, pending_tool_calls = '[]'::jsonb,
             step_count = $3, run_token_count = $4,
             status = 'running', updated_at = now()
         WHERE chat_id = $1 AND user_id IS NOT DISTINCT FROM $5`,
        [
          chatId,
          JSON.stringify(transition.messages),
          transition.stepCount,
          transition.runTokenCount,
          userId,
        ],
      );
    } else {
      await client.query(
        `INSERT INTO chat_agent_sessions
          (chat_id, user_id, messages, pending_tool_calls, step_count, run_token_count, status)
         VALUES ($1, $2, $3, '[]'::jsonb, $4, $5, 'running')`,
        [
          chatId,
          userId,
          JSON.stringify(transition.messages),
          transition.stepCount,
          transition.runTokenCount,
        ],
      );
    }

    await client.query("COMMIT");
    return { ...transition, validationResult, approvalResult };
  } catch (error) {
    await client.query("ROLLBACK");
    throw error;
  } finally {
    client.release();
  }
}

export async function finishChatRun({
  chatId,
  userId,
  runMessageId,
  messages,
  stepCount,
  runTokenCount,
  orderSnapshots = new Map(),
}: {
  chatId: string;
  userId: string | null;
  runMessageId: string;
  messages: UIMessage[];
  stepCount: number;
  runTokenCount: number;
  orderSnapshots?: ReadonlyMap<string, OrderApprovalSnapshot>;
}) {
  const pendingToolCalls = getPendingToolCalls(messages, orderSnapshots);
  const status = pendingToolCalls.length > 0 ? "awaiting_approval" : "ready";
  // The saved last user message fences out late writes from a recovered run.
  const result = await getDatabasePool().query(
    `UPDATE chat_agent_sessions
     SET messages = $2, pending_tool_calls = $3, step_count = $4,
         run_token_count = $5, status = $6, updated_at = now()
     WHERE chat_id = $1 AND user_id IS NOT DISTINCT FROM $7 AND status = 'running'
       AND messages->-1->>'id' = $8`,
    [
      chatId,
      JSON.stringify(messages),
      JSON.stringify(pendingToolCalls),
      stepCount,
      runTokenCount,
      status,
      userId,
      runMessageId,
    ],
  );

  if (result.rowCount !== 1) {
    throw new Error("The chat checkpoint could not be saved.");
  }
}

export async function releaseFailedChatRun(
  chatId: string,
  userId: string | null,
  runMessageId: string,
) {
  await getDatabasePool().query(
    `UPDATE chat_agent_sessions SET status = 'ready', updated_at = now()
     WHERE chat_id = $1 AND user_id IS NOT DISTINCT FROM $2 AND status = 'running'
       AND messages->-1->>'id' = $3`,
    [chatId, userId, runMessageId],
  );
}
