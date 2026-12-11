import { isDeepStrictEqual } from "node:util";
import type { UIMessage } from "ai";
import { type QueryResultRow } from "pg";
import { getDatabasePool } from "@/lib/database";
import { isRecordUpdateNoop, updateRecord } from "@/lib/agent-tools";

export type PendingToolCall = {
  approvalId: string;
  toolCallId: string;
  toolName: string;
  input: unknown;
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
};

type SessionTransition = {
  messages: UIMessage[];
  stepCount: number;
  runTokenCount: number;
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

function getPendingToolCalls(messages: UIMessage[]): PendingToolCall[] {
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
        pending.push({
          approvalId: part.approval.id,
          toolCallId: part.toolCallId,
          toolName: part.type.slice("tool-".length),
          input: part.input,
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
    const staleNoOpCalls = pendingToolCalls.filter((pendingToolCall) => {
      if (pendingToolCall.toolName !== "update_record") return false;
      if (!pendingToolCall.input || typeof pendingToolCall.input !== "object") {
        return false;
      }
      const input = pendingToolCall.input as {
        record_id?: unknown;
        patch?: unknown;
      };
      if (
        typeof input.record_id !== "string" ||
        !input.patch ||
        typeof input.patch !== "object"
      ) {
        return false;
      }
      return isRecordUpdateNoop(
        input.record_id,
        input.patch as Parameters<typeof isRecordUpdateNoop>[1],
      );
    });

    if (
      pendingToolCalls.length === 0 ||
      staleNoOpCalls.length !== pendingToolCalls.length
    ) {
      throw new Error("This chat session is not ready for a new message.");
    }

    const sanitizedMessages = structuredClone(session.messages);
    for (const staleCall of staleNoOpCalls) {
      const input = staleCall.input as {
        record_id: string;
        patch: Parameters<typeof isRecordUpdateNoop>[1];
      };
      const output = updateRecord(input.record_id, input.patch);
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
  };
}

export function prepareSessionTransition(
  session: Pick<
    ChatSession,
    "messages" | "pendingToolCalls" | "stepCount" | "runTokenCount" | "status"
  > | null,
  request: SessionTransitionRequest,
  validateToolInput: ToolInputValidator,
): SessionTransition {
  return request.type === "message"
    ? prepareMessageTransition(session, request.message)
    : prepareApprovalTransition(
        session,
        request.approvalResponses,
        validateToolInput,
      );
}

function toChatSession(row: ChatSessionRow): ChatSession {
  return {
    chatId: row.chat_id,
    messages: row.messages,
    pendingToolCalls: row.pending_tool_calls,
    stepCount: row.step_count,
    runTokenCount: row.run_token_count,
    status: row.status,
  };
}

export async function getChatSession(chatId: string, userId: string | null) {
  const result = await getDatabasePool().query<ChatSessionRow>(
    `SELECT chat_id, messages, pending_tool_calls, step_count, run_token_count, status, user_id
     FROM chat_agent_sessions
     WHERE chat_id = $1 AND user_id IS NOT DISTINCT FROM $2`,
    [chatId, userId],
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

export async function beginChatRun<T>(
  chatId: string,
  userId: string | null,
  request: SessionTransitionRequest,
  validateToolInput: ToolInputValidator,
  validateTransition: (transition: SessionTransition) => Promise<T> | T,
) {
  const client = await getDatabasePool().connect();

  try {
    await client.query("BEGIN");
    const result = await client.query<ChatSessionRow>(
      `SELECT chat_id, messages, pending_tool_calls, step_count, run_token_count, status, user_id
       FROM chat_agent_sessions
       WHERE chat_id = $1 AND user_id IS NOT DISTINCT FROM $2
       FOR UPDATE`,
      [chatId, userId],
    );
    const existing = result.rows[0] ? toChatSession(result.rows[0]) : null;
    const transition = prepareSessionTransition(
      existing,
      request,
      validateToolInput,
    );
    const validationResult = await validateTransition(transition);

    if (existing) {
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
    return { ...transition, validationResult };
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
  messages,
  stepCount,
  runTokenCount,
}: {
  chatId: string;
  userId: string | null;
  messages: UIMessage[];
  stepCount: number;
  runTokenCount: number;
}) {
  const pendingToolCalls = getPendingToolCalls(messages);
  const status = pendingToolCalls.length > 0 ? "awaiting_approval" : "ready";
  const result = await getDatabasePool().query(
    `UPDATE chat_agent_sessions
     SET messages = $2, pending_tool_calls = $3, step_count = $4,
         run_token_count = $5, status = $6, updated_at = now()
     WHERE chat_id = $1 AND user_id IS NOT DISTINCT FROM $7 AND status = 'running'`,
    [
      chatId,
      JSON.stringify(messages),
      JSON.stringify(pendingToolCalls),
      stepCount,
      runTokenCount,
      status,
      userId,
    ],
  );

  if (result.rowCount !== 1) {
    throw new Error("The chat checkpoint could not be saved.");
  }
}
