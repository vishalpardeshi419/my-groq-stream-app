"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Check,
  FileText,
  LoaderCircle,
  Pencil,
  Send,
  ShieldAlert,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { useChat } from "@ai-sdk/react";
import { authClient } from "@/lib/auth-client";
import { getChatToolRiskClass } from "@/lib/chat-tool-risk";
import { RuntimeLogsPanel } from "@/components/runtime-logs-panel";
import type { RetrievalTrace } from "@/lib/rag/retrieval-trace";
import { RetrievalTracePanel } from "@/components/retrieval-trace-panel";
import {
  claimApprovalDecision,
  getChatRequestFailureMessage,
  getApprovalResponsesForResume,
  shouldSubmitApprovalResumeOnce,
} from "@/lib/chat-approval-ui";
import {
  DefaultChatTransport,
  type UIMessage,
} from "ai";

type TokenAuditMetrics = {
  requestId: string;
  chatId: string;
  requestedAt: string;
  latencyMs: number;
  status: "completed" | "aborted" | "failed" | "rejected";
  estimatedInputTokens: number | null;
  inputTokens: number | null;
  outputTokens: number | null;
  totalRunTokens: number | null;
  maxRunTokens: number;
  tokenBudgetExceeded: boolean;
  cumulativeRunTokens?: number | null;
  partialOutputTokenEstimate?: number;
};

type DocumentCitation = {
  id: number | string;
  chunkId: string;
  sourceFile: string;
  pageNumber: number | null;
  sectionTitle: string | null;
};

type AnswerSourceInfo = {
  mode: "document" | "not-in-document" | "general" | "unverified" | "error";
  label: string;
};

type DocumentQueryDiagnostic = {
  query: string;
  passedThreshold: boolean;
  candidateCount: number;
  topCandidates: Array<{
    rank: number;
    chunkId: string;
    pageNumber: number | null;
    similarity: number;
    rrfScore: number;
  }>;
};

type ChatData = {
  "token-audit": TokenAuditMetrics;
  "document-citations": DocumentCitation[];
  "document-retrieval-trace": RetrievalTrace;
  "answer-source": AnswerSourceInfo;
  "document-query-diagnostics": DocumentQueryDiagnostic[];
};
type ChatMessage = UIMessage<unknown, ChatData>;
type ChatToolPart = Extract<
  ChatMessage["parts"][number],
  { type: `tool-${string}` }
>;

function isToolPart(
  part: ChatMessage["parts"][number],
): part is ChatToolPart {
  return part.type.startsWith("tool-") && "toolCallId" in part;
}

function partInput(part: ChatMessage["parts"][number]) {
  return isToolPart(part) && "input" in part ? part.input : undefined;
}

function hasVisibleAssistantContent(message: ChatMessage) {
  return message.parts.some((part) => {
    if (part.type === "text") return part.text.trim().length > 0;
    if (part.type === "data-document-citations") return part.data.length > 0;
    if (part.type === "data-document-query-diagnostics") {
      return part.data.length > 0;
    }
    if (
      part.type === "data-answer-source" ||
      part.type === "data-document-retrieval-trace"
    ) {
      return true;
    }
    return isToolPart(part);
  });
}

export default function ChatComponent() {
  const router = useRouter();
  const { data: authSession, isPending: isAuthPending } = authClient.useSession();
  const [input, setInput] = useState("");
  const [generalMode, setGeneralMode] = useState(false);
  const [isLogsOpen, setIsLogsOpen] = useState(true);
  const [isClearingChat, setIsClearingChat] = useState(false);
  const [auditMetrics, setAuditMetrics] = useState<TokenAuditMetrics | null>(null);
  const [chatId, setChatId] = useState("");
  const [loadedOwnerKey, setLoadedOwnerKey] = useState<string | null>(null);
  const [restoreError, setRestoreError] = useState("");
  const [editingApprovalId, setEditingApprovalId] = useState<string | null>(null);
  const [editedInputs, setEditedInputs] = useState<Record<string, string>>({});
  const [declineReason, setDeclineReason] = useState("");
  const [submittingApprovalIds, setSubmittingApprovalIds] = useState<Set<string>>(
    () => new Set(),
  );
  const approvalResumeGateRef = useRef({ armed: false });
  const approvalResumeInFlightRef = useRef(false);
  const submittedApprovalIdsRef = useRef(new Set<string>());
  const chatScrollRef = useRef<HTMLDivElement>(null);
  const shouldFollowChatRef = useRef(true);
  const transport = useMemo(
    () => new DefaultChatTransport<ChatMessage>({
      api: "/api/chat",
      prepareSendMessagesRequest: ({ messages }) => {
        const latestMessage = messages.at(-1);
        const approvalResponses = getApprovalResponsesForResume(messages);
        if (
          approvalResponses.length > 0 &&
          latestMessage?.role === "assistant"
        ) {
          return {
            body: { chatId, approvalResponses, generalMode },
          };
        }
        return {
          body: {
            chatId,
            generalMode,
            ...(latestMessage ? { message: latestMessage } : {}),
          },
        };
      },
    }),
    [chatId, generalMode],
  );
  const {
    messages,
    sendMessage,
    stop,
    status,
    error,
    setMessages,
    addToolApprovalResponse,
  } = useChat<ChatMessage>({
    transport,
    sendAutomaticallyWhen: ({ messages: currentMessages }) =>
      shouldSubmitApprovalResumeOnce(
        approvalResumeGateRef.current,
        currentMessages,
      ),
    onError: (err) => {
      console.error("UI Stream disconnect:", err);
      const approvalResumeFailed = approvalResumeInFlightRef.current;
      approvalResumeInFlightRef.current = false;
      approvalResumeGateRef.current.armed = false;
      submittedApprovalIdsRef.current.clear();
      setSubmittingApprovalIds(new Set());
      setRestoreError(getChatRequestFailureMessage(approvalResumeFailed));
    },
    onFinish() {
      approvalResumeInFlightRef.current = false;
      approvalResumeGateRef.current.armed = false;
      submittedApprovalIdsRef.current.clear();
      setSubmittingApprovalIds(new Set());
    },
    onData(dataPart) {
      if (dataPart.type === "data-token-audit") {
        setAuditMetrics(dataPart.data);
      }
    },
  });

  useEffect(() => {
    const scrollContainer = chatScrollRef.current;
    if (!scrollContainer) return;
    const isGenerating = status === "submitted" || status === "streaming";
    if (!shouldFollowChatRef.current && !isGenerating) return;

    const frame = window.requestAnimationFrame(() => {
      scrollContainer.scrollTop = scrollContainer.scrollHeight;
    });
    return () => window.cancelAnimationFrame(frame);
  }, [auditMetrics, messages, status]);

  useEffect(() => {
    if (isAuthPending || !authSession?.user.id) return;

    const ownerKey = authSession.user.id;
    const storageKey = `groq-stream-chat-id:${ownerKey}`;
    const savedChatId = window.localStorage.getItem(storageKey);
    const nextChatId = savedChatId ?? window.crypto.randomUUID();
    window.localStorage.setItem(storageKey, nextChatId);
    const controller = new AbortController();
    fetch(`/api/chat?chatId=${encodeURIComponent(nextChatId)}`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) {
          throw new Error("Unable to load the saved conversation.");
        }
        return (await response.json()) as { messages: ChatMessage[] };
      })
      .then(({ messages: savedMessages }) => {
        if (controller.signal.aborted) return;
        setMessages(savedMessages);
        setRestoreError("");
      })
      .catch((restoreError: unknown) => {
        if (controller.signal.aborted) return;
        setMessages([]);
        setRestoreError(
          restoreError instanceof Error
            ? restoreError.message
            : "Unable to load the saved conversation.",
        );
      })
      .finally(() => {
        if (controller.signal.aborted) return;
        setChatId(nextChatId);
        setLoadedOwnerKey(ownerKey);
      });
    return () => controller.abort();
  }, [authSession?.user.id, isAuthPending, setMessages]);

  const isRestoring =
    isAuthPending ||
    loadedOwnerKey !== (authSession?.user.id ?? "anonymous");
  const isLoading = status === "submitted" || status === "streaming";
  const pendingApproval = messages.some((message) =>
    message.parts.some(
      (part) => isToolPart(part) && part.state === "approval-requested",
    ),
  );

  async function clearChat() {
    if (!chatId || isLoading || isRestoring || isClearingChat) return;
    if (
      !window.confirm(
        "Delete this chat and its saved conversation? This cannot be undone.",
      )
    ) {
      return;
    }

    setIsClearingChat(true);
    try {
      const response = await fetch(
        `/api/chat?chatId=${encodeURIComponent(chatId)}`,
        { method: "DELETE" },
      );
      if (!response.ok) {
        throw new Error(
          response.status === 409
            ? "A response is still running. Stop it before deleting this chat."
            : "Unable to delete the saved conversation. Please try again.",
        );
      }

      setMessages([]);
      setInput("");
      approvalResumeInFlightRef.current = false;
      approvalResumeGateRef.current.armed = false;
      submittedApprovalIdsRef.current.clear();
      setSubmittingApprovalIds(new Set());
      setEditedInputs({});
      setEditingApprovalId(null);
      setAuditMetrics(null);
      setRestoreError("");
      shouldFollowChatRef.current = true;
    } catch (clearError) {
      setRestoreError(
        clearError instanceof Error
          ? clearError.message
          : "Unable to delete the saved conversation. Please try again.",
      );
    } finally {
      setIsClearingChat(false);
    }
  }

  async function respondToApproval({
    approvalId,
    approved,
    reason,
    editedInput,
  }: {
    approvalId: string;
    approved: boolean;
    reason?: string;
    editedInput?: unknown;
  }) {
    const approvalIsPending = messages.some(
      (message) =>
        message.role === "assistant" &&
        message.parts.some(
          (part) =>
            isToolPart(part) &&
            part.state === "approval-requested" &&
            part.approval.id === approvalId,
        ),
    );
    if (!approvalIsPending) {
      setRestoreError("This approval request is no longer pending.");
      return;
    }
    if (!claimApprovalDecision(submittedApprovalIdsRef.current, approvalId)) {
      return;
    }

    setSubmittingApprovalIds((current) => new Set(current).add(approvalId));
    setRestoreError("");
    approvalResumeInFlightRef.current = true;
    approvalResumeGateRef.current.armed = true;

    if (editedInput !== undefined) {
      setMessages((currentMessages) =>
        currentMessages.map((message) => ({
          ...message,
          parts: message.parts.map((part) => {
            if (
              !isToolPart(part) ||
              part.state !== "approval-requested" ||
              part.approval.id !== approvalId
            ) {
              return part;
            }
            return { ...part, input: editedInput };
          }),
        })),
      );
    }

    try {
      await addToolApprovalResponse({
        id: approvalId,
        approved,
        ...(reason ? { reason } : {}),
      });
      setEditingApprovalId(null);
    } catch (approvalError) {
      approvalResumeInFlightRef.current = false;
      submittedApprovalIdsRef.current.delete(approvalId);
      approvalResumeGateRef.current.armed = false;
      setSubmittingApprovalIds((current) => {
        const next = new Set(current);
        next.delete(approvalId);
        return next;
      });
      setRestoreError(
        approvalError instanceof Error
          ? approvalError.message
          : "Unable to submit the approval decision.",
      );
    }
  }

  if (isAuthPending || !authSession) {
    return (
      <main className="flex min-h-dvh items-center justify-center bg-[#090c12] p-6 text-slate-100">
        {isAuthPending ? (
          <p role="status">Checking session...</p>
        ) : (
          <div className="space-y-3 text-center">
            <p>Sign in to use chat.</p>
            <p className="text-sm text-slate-400">
              Previous anonymous chats are no longer accessible.
            </p>
            <a href="/login" className="text-blue-400 hover:text-blue-300">Sign in</a>
          </div>
        )}
      </main>
    );
  }

  return (
    <div className="relative flex h-dvh justify-center overflow-hidden bg-[#090c12]">
      {isLogsOpen && (
        <button
          type="button"
          onClick={() => setIsLogsOpen(false)}
          aria-label="Close runtime logs"
          className="fixed inset-0 z-20 bg-black/60 md:hidden"
        />
      )}
      <main
        className={`flex h-dvh min-w-0 flex-col gap-1 overflow-hidden px-4 pb-4 pt-3 text-slate-100 sm:px-6 ${
          isLogsOpen
            ? "w-full max-w-6xl flex-1"
            : "mx-auto w-full max-w-6xl"
        }`}
      >
      <header className="shrink-0 border-b border-slate-800 pb-4 pt-2">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h1 className="text-lg font-semibold tracking-tight sm:text-xl">
              Groq + Next.js Streaming Chat
            </h1>
            <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-400">
              Risky actions pause for your approval and resume from a saved chat.
            </p>
          </div>
          <div className="flex flex-col gap-3 sm:items-end">
            <nav
              aria-label="Primary navigation"
              className="flex flex-wrap items-center gap-3 text-sm"
            >
              <button
                type="button"
                onClick={() => void clearChat()}
                disabled={
                  isLoading || isRestoring || !chatId || isClearingChat
                }
                aria-label="Clear chat"
                className="inline-flex h-9 items-center gap-2 rounded-lg border border-red-900/70 px-3 text-red-200 transition-colors hover:bg-red-950/60 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Trash2 aria-hidden="true" className="h-4 w-4" />
                {isClearingChat ? "Clearing…" : "Clear chat"}
              </button>
              <button
                type="button"
                onClick={() => setIsLogsOpen((open) => !open)}
                aria-controls="runtime-logs-drawer"
                aria-expanded={isLogsOpen}
                className="inline-flex h-9 items-center gap-2 rounded-lg border border-slate-700 px-3 text-slate-200 transition-colors hover:bg-slate-800"
              >
                <FileText aria-hidden="true" className="h-4 w-4" />
                {isLogsOpen ? "Hide logs" : "Show logs"}
              </button>
              {authSession && (
                <a
                  href="/documents"
                  className="text-slate-300 hover:text-white"
                >
                  Documents
                </a>
              )}
              <a href="/traces" className="text-slate-300 hover:text-white">
                Traces
              </a>
              <div className="flex flex-wrap items-center gap-3 text-sm">
                {isAuthPending ? (
                  <span className="text-xs text-slate-400" role="status">
                    Checking session…
                  </span>
                ) : authSession ? (
                  <>
                    <a
                      href="/account/security"
                      className="text-slate-300 hover:text-white"
                    >
                      Security
                    </a>

                    <button
                      type="button"
                      onClick={async () => {
                        try {
                          const result = await authClient.signOut();
                          if (result.error) {
                            setRestoreError("Unable to sign out. Please try again.");
                            return;
                          }
                          router.replace("/login");
                        } catch {
                          setRestoreError("Unable to sign out. Please try again.");
                        }
                      }}
                      className="text-slate-300 hover:text-white"
                    >
                      Sign out
                    </button>
                    <span className="hidden max-w-48 truncate rounded-lg border border-slate-700 bg-white p-2 text-xs text-slate-700 lg:inline">
                      {authSession.user.name ?? authSession.user.email}
                    </span>
                  </>
                ) : (
                  <a href="/login" className="text-slate-300 hover:text-white">
                    Sign in
                  </a>
                )}
              </div>
            </nav>
            <div className="max-w-lg text-xs leading-relaxed text-slate-400 sm:text-right bg-blue-900/50 p-2 rounded-lg border border-slate-700">
              <p>
                {generalMode
                  ? "Document answers take priority; general knowledge is used only when no relevant document chunk is found."
                  : "Document-grounded mode is active. Unsupported questions receive an explicit abstention."}
              </p>
              <label className="mt-1 flex items-start gap-2 sm:justify-end">
                <input
                  type="checkbox"
                  checked={generalMode}
                  onChange={(event) =>
                    setGeneralMode(event.currentTarget.checked)
                  }
                  disabled={isLoading || pendingApproval}
                  aria-label="Allow a general-knowledge fallback when the document does not cover it"
                  className="mt-0.5 accent-blue-500"
                />
                <span>
                  Allow a general-knowledge fallback when the document does not
                  cover it
                </span>
              </label>
            </div>
          </div>
        </div>
      </header>

      {!isRestoring && auditMetrics && (
        <section
          aria-label="Latest request token metrics"
          aria-live="polite"
          className="grid shrink-0 grid-cols-2 gap-x-4 gap-y-1 rounded-xl border border-slate-800 bg-slate-900/70 p-3 text-xs text-slate-400 sm:grid-cols-3"
        >
          <span>
            Input: {auditMetrics.inputTokens ?? auditMetrics.estimatedInputTokens ?? "N/A"}
            {auditMetrics.inputTokens == null ? " estimated" : " tokens"}
          </span>
          <span>
            Output: {auditMetrics.outputTokens ?? auditMetrics.partialOutputTokenEstimate ?? "N/A"}
            {auditMetrics.outputTokens == null ? " estimated" : " tokens"}
          </span>
          <span>Latency: {auditMetrics.latencyMs} ms</span>
          <span>
            Run tokens: {auditMetrics.totalRunTokens ?? "N/A"} / {auditMetrics.maxRunTokens}
          </span>
          {auditMetrics.tokenBudgetExceeded && <span>Token budget reached</span>}
          <span>Status: {auditMetrics.status}</span>
          <span>Requested: {new Date(auditMetrics.requestedAt).toLocaleString()}</span>
        </section>
      )}

      <div
        ref={chatScrollRef}
        onScroll={(event) => {
          const element = event.currentTarget;
          shouldFollowChatRef.current =
            element.scrollHeight - element.scrollTop - element.clientHeight < 48;
        }}
        className="chat-scroll min-h-0 flex-1 space-y-4 overflow-y-auto overscroll-contain py-2"
      >
        {isRestoring && (
          <div
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-300"
            role="status"
          >
            <LoaderCircle
              aria-hidden="true"
              className="h-4 w-4 animate-spin text-blue-400 motion-reduce:animate-none"
            />
            Loading conversation
          </div>
        )}
        {(isRestoring ? [] : messages)
          .filter(
            (message) =>
              message.role !== "assistant" ||
              hasVisibleAssistantContent(message),
          )
          .map((message) => (
          <div
            key={message.id}
            className={`flex ${
              message.role === "user" ? "justify-end" : "justify-start"
            }`}
          >
            <div
              className={`max-w-[92%] rounded-2xl px-4 py-3 text-sm leading-relaxed shadow-sm sm:max-w-[85%] ${
                message.role === "user"
                  ? "bg-blue-600 text-white"
                  : "border border-slate-700/80 bg-slate-800/90 text-slate-100"
              }`}
            >
              {message.parts.map((part, index) => {
                if (part.type === "text") {
                  return (
                    <p
                      key={`${message.id}-${index}`}
                      className="whitespace-pre-wrap"
                    >
                      {part.text}
                    </p>
                  );
                }

                if (part.type === "data-document-citations") {
                  if (message.role !== "assistant" || part.data.length === 0) {
                    return null;
                  }
                  return (
                    <section
                      key={`${message.id}-document-citations`}
                      className="mt-3 border-t border-slate-600 pt-2 text-xs"
                      aria-label="Document citations"
                    >
                      <h3 className="mb-1 font-semibold">Sources</h3>
                      <ul className="list-none space-y-1">
                        {part.data.map((citation) => (
                          <li key={`${citation.id}-${citation.chunkId}`}>
                            <span className="font-medium">[{citation.id}]</span>{" "}
                            {citation.sourceFile}
                            {citation.pageNumber != null &&
                              ` · Page ${citation.pageNumber}`}
                            {citation.sectionTitle &&
                              ` · ${citation.sectionTitle}`}
                          </li>
                        ))}
                      </ul>
                    </section>
                  );
                }

                if (part.type === "data-answer-source") {
                  if (message.role !== "assistant") return null;
                  return (
                    <p
                      key={`${message.id}-answer-source`}
                      className="mt-2 border-t border-slate-600 pt-2 text-xs text-slate-400"
                    >
                      Source: {part.data.label}
                    </p>
                  );
                }

                if (part.type === "data-document-query-diagnostics") {
                  if (message.role !== "assistant") return null;
                  return (
                    <details
                      key={`${message.id}-document-query-diagnostics`}
                      className="mt-2 rounded-lg border border-slate-600 p-3 text-xs"
                    >
                      <summary className="cursor-pointer font-medium">
                        Query decomposition and relevance
                      </summary>
                      <ol className="mt-2 space-y-2">
                        {part.data.map((diagnostic, queryIndex) => (
                          <li key={`${queryIndex}-${diagnostic.query}`}>
                            <p>
                              {diagnostic.passedThreshold
                                ? "Covered"
                                : "Not covered"}{" "}
                              · {diagnostic.query}
                            </p>
                            <ol className="ml-4 list-decimal">
                              {diagnostic.topCandidates.map((candidate) => (
                                <li key={candidate.chunkId}>
                                  #{candidate.rank} · Page{" "}
                                  {candidate.pageNumber ?? "unknown"} ·
                                  similarity {candidate.similarity.toFixed(3)} ·
                                  RRF {candidate.rrfScore.toFixed(6)}
                                </li>
                              ))}
                            </ol>
                          </li>
                        ))}
                      </ol>
                    </details>
                  );
                }

                if (part.type === "data-document-retrieval-trace") {
                  if (message.role !== "assistant") return null;
                  return (
                    <RetrievalTracePanel
                      key={`${message.id}-document-retrieval-trace`}
                      trace={part.data}
                    />
                  );
                }

                if (!isToolPart(part)) return null;

                const toolName = part.type.slice("tool-".length);
                const toolInput = partInput(part);
                const approval =
                  "approval" in part ? part.approval : undefined;
                const isAwaitingApproval =
                  part.state === "approval-requested" && approval != null;
                const riskClass = getChatToolRiskClass(toolName);

                return (
                  <section
                    key={`${message.id}-${part.toolCallId}`}
                    className="mt-3 min-w-64 rounded-lg border border-slate-600 bg-slate-900 p-3 text-slate-100"
                    aria-label={`Tool ${toolName}`}
                  >
                    <div className="flex items-center gap-2 font-semibold">
                      {isAwaitingApproval && (
                        <ShieldAlert className="h-4 w-4 text-amber-600" />
                      )}
                      <span>{toolName}</span>
                      <span className="text-xs font-normal text-slate-400">
                        Risk: {riskClass.replaceAll("-", " ")}
                      </span>
                      {isAwaitingApproval && (
                        <span className="ml-auto text-xs text-amber-400">
                          Approval required
                        </span>
                      )}
                    </div>
                    <pre className="mt-2 overflow-x-auto whitespace-pre-wrap text-xs">
                      {JSON.stringify(toolInput, null, 2)}
                    </pre>

                    {isAwaitingApproval && (
                      <div className="mt-3 space-y-2 border-t pt-3">
                        {editingApprovalId === approval.id ? (
                          <>
                            <label
                              className="block text-xs font-medium"
                              htmlFor={`tool-input-${approval.id}`}
                            >
                              Edit arguments (JSON)
                            </label>
                            <textarea
                              id={`tool-input-${approval.id}`}
                              value={
                                editedInputs[approval.id] ??
                                JSON.stringify(toolInput, null, 2)
                              }
                              onChange={(event) =>
                                setEditedInputs((current) => ({
                                  ...current,
                                  [approval.id]: event.currentTarget.value,
                                }))
                              }
                              rows={5}
                              className="w-full rounded-lg border border-slate-600 bg-slate-950 p-2 font-mono text-xs text-slate-100"
                            />
                            <div className="flex flex-wrap gap-2">
                              <button
                                type="button"
                                disabled={
                                  isLoading ||
                                  submittingApprovalIds.has(approval.id)
                                }
                                onClick={() => {
                                  try {
                                    const nextInput = JSON.parse(
                                      editedInputs[approval.id] ??
                                        JSON.stringify(toolInput),
                                    ) as unknown;
                                    void respondToApproval({
                                      approvalId: approval.id,
                                      approved: true,
                                      editedInput: nextInput,
                                    });
                                  } catch {
                                    setRestoreError(
                                      "Edited arguments must be valid JSON.",
                                    );
                                  }
                                }}
                                className="inline-flex items-center gap-1 rounded bg-emerald-600 px-3 py-1.5 text-xs text-white disabled:opacity-50"
                              >
                                <Check className="h-3.5 w-3.5" />
                                Approve edited action
                              </button>
                              <button
                                type="button"
                                onClick={() => setEditingApprovalId(null)}
                                className="inline-flex items-center gap-1 rounded-lg border border-slate-600 px-3 py-1.5 text-xs transition-colors hover:bg-slate-800"
                              >
                                <X className="h-3.5 w-3.5" />
                                Cancel
                              </button>
                            </div>
                          </>
                        ) : (
                          <>
                            <label
                              className="block text-xs font-medium"
                              htmlFor={`decline-reason-${approval.id}`}
                            >
                              Optional note for this decision
                            </label>
                            <textarea
                              id={`decline-reason-${approval.id}`}
                              value={declineReason}
                              placeholder="Optional"
                              onChange={(event) =>
                                setDeclineReason(event.currentTarget.value)
                              }
                              rows={2}
                              className="w-full rounded-lg border border-slate-600 bg-slate-950 p-2 text-xs text-slate-100"
                            />
                            <div className="flex flex-wrap gap-2">
                              <button
                                type="button"
                                disabled={
                                  isLoading ||
                                  submittingApprovalIds.has(approval.id)
                                }
                                onClick={() =>
                                  void respondToApproval({
                                    approvalId: approval.id,
                                    approved: true,
                                  })
                                }
                                className="inline-flex items-center gap-1 rounded bg-emerald-600 px-3 py-1.5 text-xs text-white disabled:opacity-50"
                              >
                                <Check className="h-3.5 w-3.5" />
                                Approve
                              </button>
                              <button
                                type="button"
                                onClick={() => setEditingApprovalId(approval.id)}
                                className="inline-flex items-center gap-1 rounded-lg border border-slate-600 px-3 py-1.5 text-xs transition-colors hover:bg-slate-800"
                              >
                                <Pencil className="h-3.5 w-3.5" />
                                Edit
                              </button>
                              <button
                                type="button"
                                disabled={
                                  isLoading ||
                                  submittingApprovalIds.has(approval.id)
                                }
                                onClick={() =>
                                  void respondToApproval({
                                    approvalId: approval.id,
                                    approved: false,
                                    ...(declineReason.trim()
                                      ? {
                                          reason: `User declined: ${declineReason.trim()}`,
                                        }
                                      : {}),
                                  })
                                }
                                className="inline-flex items-center gap-1 rounded bg-red-600 px-3 py-1.5 text-xs text-white disabled:opacity-50"
                              >
                                <X className="h-3.5 w-3.5" />
                                Reject
                              </button>
                            </div>
                          </>
                        )}
                      </div>
                    )}

                    {part.state === "output-available" && (
                      <pre className="mt-2 overflow-x-auto whitespace-pre-wrap border-t pt-2 text-xs">
                        {JSON.stringify(part.output, null, 2)}
                      </pre>
                    )}
                    {part.state === "output-error" && (
                      <p className="mt-2 border-t pt-2 text-xs text-red-600">
                        {part.errorText}
                      </p>
                    )}
                  </section>
                );
              })}
            </div>
          </div>
          ))}

        {isLoading && (
          <div className="flex justify-start">
            <div
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-800/90 px-3 py-2 text-xs text-slate-300"
              role="status"
            >
              <LoaderCircle
                aria-hidden="true"
                className="h-4 w-4 animate-spin text-blue-400 motion-reduce:animate-none"
              />
              Thinking
            </div>
          </div>
        )}

        {!isRestoring && (error || restoreError) && (
          <div className="rounded-xl border border-red-900/70 bg-red-950/60 p-3 text-sm text-red-200">
            {restoreError || "Stream connection failed. Please try again."}
          </div>
        )}
      </div>

      <form
        onSubmit={(event) => {
          event.preventDefault();
          const text = input.trim();
          if (
            !text ||
            isLoading ||
            isRestoring ||
            isClearingChat ||
            pendingApproval ||
            !chatId
          ) {
            return;
          }
          setAuditMetrics(null);
          setRestoreError("");
          shouldFollowChatRef.current = true;
          void sendMessage({ text });
          setInput("");
        }}
        className="shrink-0 border-t border-slate-800 pt-3"
      >
        <div className="flex gap-2">
          <input
            value={input}
            onChange={(event) => setInput(event.currentTarget.value)}
            placeholder={
              pendingApproval
                ? "Respond to the pending action above"
                : "Ask Groq something..."
            }
            disabled={isRestoring || isClearingChat || pendingApproval}
            className="min-w-0 flex-1 rounded-xl border border-slate-700 bg-slate-900/70 px-4 py-3 text-sm text-slate-100 placeholder:text-slate-500 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/30 disabled:opacity-60"
          />

          {isLoading ? (
            <button
              type="button"
              onClick={stop}
              className="flex min-w-[44px] items-center justify-center rounded-xl bg-red-500 p-3 text-white transition-colors hover:bg-red-600"
              title="Stop generation"
            >
              <Square className="h-4 w-4 fill-current" />
            </button>
          ) : (
            <button
              type="submit"
              disabled={
                !input.trim() ||
                isRestoring ||
                isClearingChat ||
                pendingApproval ||
                !chatId
              }
              className="flex min-w-[44px] items-center justify-center rounded-xl bg-blue-600 p-3 text-white transition-colors hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
              title="Send message"
            >
              <Send className="h-4 w-4" />
            </button>
          )}
        </div>
      </form>
      </main>
      <aside
        id="runtime-logs-drawer"
        aria-label="Runtime logs drawer"
        className={
          isLogsOpen
            ? "fixed inset-y-0 right-0 z-30 h-dvh w-[min(26rem,calc(100vw-1.5rem))] border-l border-slate-800 shadow-2xl md:static md:h-dvh md:w-[22rem] md:shrink-0"
            : "hidden"
        }
      >
        <RuntimeLogsPanel
          isOpen={isLogsOpen}
          onClose={() => setIsLogsOpen(false)}
        />
      </aside>
    </div>
  );
}
