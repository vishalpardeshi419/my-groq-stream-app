import {
  isToolUIPart,
  lastAssistantMessageIsCompleteWithApprovalResponses,
  type UIMessage,
} from "ai";

export type ApprovalResumeResponse = {
  id: string;
  approved: boolean;
  reason?: string;
  input?: unknown;
};

export function getApprovalResponsesForResume(
  messages: UIMessage[],
  submittedIds?: ReadonlySet<string>,
): ApprovalResumeResponse[] {
  const latestMessage = messages.at(-1);
  if (latestMessage?.role !== "assistant") return [];

  return latestMessage.parts.flatMap((part) => {
    if (!isToolUIPart(part) || part.state !== "approval-responded") {
      return [];
    }
    if (submittedIds?.has(part.approval.id)) {
      return [];
    }

    return [{
      id: part.approval.id,
      approved: part.approval.approved,
      ...(part.approval.reason ? { reason: part.approval.reason } : {}),
      input: part.input,
    }];
  });
}

export function shouldSubmitApprovalResumeOnce(
  gate: { armed: boolean },
  messages: UIMessage[],
) {
  if (
    !gate.armed ||
    !lastAssistantMessageIsCompleteWithApprovalResponses({ messages })
  ) {
    return false;
  }

  gate.armed = false;
  return true;
}

export function claimApprovalDecision(
  submittedIds: Set<string>,
  approvalId: string,
) {
  if (submittedIds.has(approvalId)) return false;
  submittedIds.add(approvalId);
  return true;
}
