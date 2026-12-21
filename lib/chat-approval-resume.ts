import type { ModelMessage, UIMessage } from "ai";
import {
  CHAT_TOOL_INPUT_SCHEMAS,
  type createChatTools,
} from "@/lib/chat-tools";
import { logStructuredEvent } from "@/lib/llm";

type ChatTools = ReturnType<typeof createChatTools>;
type ChatToolPart = Extract<
  UIMessage["parts"][number],
  { type: `tool-${string}` }
>;

export type ResolvedApprovalCall =
  | { toolCallId: string; outcome: "denied" }
  | { toolCallId: string; outcome: "available"; output: unknown }
  | { toolCallId: string; outcome: "error"; errorText: string };

export type ApprovalResumeResult = {
  messages: UIMessage[];
  answer: string;
  calls: ResolvedApprovalCall[];
};

function isToolPart(part: UIMessage["parts"][number]): part is ChatToolPart {
  return part.type.startsWith("tool-") && "toolCallId" in part;
}

function getToolName(part: ChatToolPart) {
  return part.type.slice("tool-".length);
}

async function executeApprovedTool({
  part,
  tools,
  messages,
  abortSignal,
}: {
  part: ChatToolPart & { state: "approval-responded" };
  tools: ChatTools;
  messages: ModelMessage[];
  abortSignal?: AbortSignal;
}) {
  const options = {
    toolCallId: part.toolCallId,
    messages,
    abortSignal,
    context: {},
  };

  switch (part.type) {
    case "tool-update_record": {
      const execute = tools.update_record.execute;
      if (!execute) throw new Error("The update tool cannot be executed.");
      const input = CHAT_TOOL_INPUT_SCHEMAS.update_record.parse(part.input);
      return execute(input, options);
    }
    case "tool-refund_order": {
      const execute = tools.refund_order.execute;
      if (!execute) throw new Error("The refund tool cannot be executed.");
      const input = CHAT_TOOL_INPUT_SCHEMAS.refund_order.parse(part.input);
      return execute(input, options);
    }
    default:
      throw new Error(`Unsupported approval tool "${getToolName(part)}".`);
  }
}

function isObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object";
}

function getToolFailure(output: unknown) {
  if (
    !isObject(output) ||
    output.ok !== false ||
    typeof output.error !== "string"
  ) {
    return null;
  }
  return output.error;
}

function describeSuccessfulAction(part: ChatToolPart, output: unknown) {
  if (part.type === "tool-update_record" && isObject(output)) {
    if (output.changed === false && typeof output.message === "string") {
      return output.message;
    }

    const record = output.record;
    if (
      isObject(record) &&
      typeof record.orderId === "string" &&
      typeof record.status === "string"
    ) {
      return `The approved update completed. Order ${record.orderId} now has status ${record.status}.`;
    }
  }

  if (part.type === "tool-refund_order" && isObject(output)) {
    if (typeof output.message === "string") {
      return `The approved refund simulation completed: ${output.message}`;
    }
  }

  return `The approved ${getToolName(part)} action completed. Tool result: ${JSON.stringify(output)}`;
}

export async function resolveApprovalResume({
  messages,
  tools,
  modelMessages,
  abortSignal,
  requestId,
  chatId,
  abortOnExecutionError = false,
}: {
  messages: UIMessage[];
  tools: ChatTools;
  modelMessages: ModelMessage[];
  abortSignal?: AbortSignal;
  requestId: string;
  chatId: string;
  abortOnExecutionError?: boolean;
}): Promise<ApprovalResumeResult> {
  const resolvedMessages = structuredClone(messages);
  const calls: ResolvedApprovalCall[] = [];
  const outcomes: string[] = [];
  let approvalCount = 0;

  for (const message of resolvedMessages) {
    for (let partIndex = 0; partIndex < message.parts.length; partIndex += 1) {
      const part = message.parts[partIndex];
      if (
        !isToolPart(part) ||
        part.state !== "approval-responded"
      ) {
        continue;
      }

      approvalCount += 1;
      if (part.approval.approved === false) {
        message.parts[partIndex] = {
          ...part,
          state: "output-denied",
          approval: { ...part.approval, approved: false },
        };
        calls.push({ toolCallId: part.toolCallId, outcome: "denied" });
        outcomes.push(
          `You rejected the proposed ${getToolName(part)} action. It was not performed.`,
        );
        continue;
      }

      if (part.approval.approved !== true) {
        throw new Error("The approval response has no decision.");
      }

      const approvedPart = {
        ...part,
        approval: { ...part.approval, approved: true as const },
      };
      try {
        const output = await executeApprovedTool({
          part: approvedPart,
          tools,
          messages: modelMessages,
          abortSignal,
        });
        message.parts[partIndex] = {
          ...approvedPart,
          state: "output-available",
          output,
        };
        calls.push({
          toolCallId: part.toolCallId,
          outcome: "available",
          output,
        });
        const failure = getToolFailure(output);
        outcomes.push(
          failure
            ? `Approval was granted, but the action did not succeed: ${failure}`
            : describeSuccessfulAction(approvedPart, output),
        );
      } catch (error) {
        const errorText =
          "The approved action could not be completed. Check the order state before trying again.";
        logStructuredEvent("chat.approval.tool_execution_failed", {
          requestId,
          chatId,
          toolName: getToolName(part),
          errorType: error instanceof Error ? error.name : typeof error,
        });
        if (abortOnExecutionError) throw new Error(errorText);
        message.parts[partIndex] = {
          ...approvedPart,
          state: "output-error",
          errorText,
        };
        calls.push({
          toolCallId: part.toolCallId,
          outcome: "error",
          errorText,
        });
        outcomes.push(errorText);
      }
    }
  }

  if (approvalCount === 0) {
    throw new Error("The approval resume contains no resolved tool calls.");
  }

  return {
    messages: resolvedMessages,
    answer: outcomes.join("\n"),
    calls,
  };
}
