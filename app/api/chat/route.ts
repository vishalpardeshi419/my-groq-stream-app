import { randomUUID } from "node:crypto";
import {
  validateUIMessages,
  convertToModelMessages,
  createUIMessageStream,
  createUIMessageStreamResponse,
  InvalidToolInputError,
  NoSuchToolError,
  toUIMessageStream,
  type ModelMessage,
  type UIMessage,
} from "ai";
import { countTokens } from "gpt-tokenizer/model/gpt-oss-120b";
import { z } from "zod";
import { auth } from "@/lib/auth";
import {
  LLM_MAX_OUTPUT_TOKENS,
  logStructuredEvent,
  streamLlm,
} from "@/lib/llm";
import {
  CHAT_TOOL_INSTRUCTIONS,
  CHAT_TOOL_SCHEMAS,
  createChatTools,
  validateChatToolInput,
} from "@/lib/chat-tools";
import {
  beginChatRun,
  DuplicateChatRequestError,
  finishChatRun,
  getChatSession,
  prepareSessionTransition,
  type SessionTransitionRequest,
} from "@/lib/chat-session-store";
import {
  getRunTokenTotal,
  isRunTokenBudgetExceeded,
  MAX_RUN_TOKENS,
  MAX_RUN_WALL_CLOCK_MS,
  MAX_TOOL_REPAIR_ATTEMPTS,
  MAX_TOOL_STEPS,
} from "@/lib/chat-tool-config";
import {
  selectRecentContextWithinBudget,
  TOKEN_PREFLIGHT_SAFETY_MARGIN,
  type TokenPreflightEstimate,
} from "@/lib/token-preflight";
import { SYSTEM_PROMPTS } from "@/lib/prompts";
import {
  buildDocumentAnswerPrompt,
  getCitedDocumentAnswer,
  mapAnswerCitations,
  NO_DOCUMENT_ANSWER,
  type AnswerCitation,
} from "@/lib/rag/answer";
import { retrieveGroundedQuestionWithTrace } from "@/lib/rag/grounded-retrieval";
import { determineAnswerPath } from "@/lib/rag/grounding";
import type { RetrievalTrace } from "@/lib/rag/retrieval-trace";
import { cleanQuestionForRetrieval } from "@/lib/rag/experimental";

export const maxDuration = 30; // Max execution time for serverless deployment

const MAX_CONTEXT_TOKENS = 131_072;
const MAX_CORRECTION_MESSAGE_CHARACTERS = 1_000;
const approvalResponseSchema = z.object({
  id: z.string().min(1).max(200),
  approved: z.boolean(),
  reason: z.string().max(1_000).optional(),
  input: z.unknown().optional(),
}).strict();
const chatRequestSchema = z
  .object({
    chatId: z.string().uuid(),
    message: z.unknown().optional(),
    approvalResponses: z.array(approvalResponseSchema).min(1).max(10).optional(),
    generalMode: z.boolean().optional(),
  })
  .strict()
  .superRefine((request, context) => {
    if ((request.message === undefined) === (request.approvalResponses === undefined)) {
      context.addIssue({
        code: "custom",
        message: "Send one user message or tool approval responses.",
      });
    }
  });
const CHAT_SYSTEM_PROMPT = `${SYSTEM_PROMPTS.defaultAssistant}\n\n${CHAT_TOOL_INSTRUCTIONS}`;
const GENERAL_MODE_SYSTEM_PROMPT = `${CHAT_SYSTEM_PROMPT}\n\nThis answer is not based on document retrieval. Do not include document citations or numbered source markers.`;
const DEFAULT_INPUT_TOKEN_BUDGET = 120_000;
const configuredInputTokenBudget = Number(
  process.env.MAX_INPUT_TOKENS ?? DEFAULT_INPUT_TOKEN_BUDGET,
);
const MAX_INPUT_TOKENS =
  Number.isInteger(configuredInputTokenBudget) && configuredInputTokenBudget > 0
    ? Math.min(
        configuredInputTokenBudget,
        MAX_CONTEXT_TOKENS -
          LLM_MAX_OUTPUT_TOKENS -
          TOKEN_PREFLIGHT_SAFETY_MARGIN,
      )
    : DEFAULT_INPUT_TOKEN_BUDGET;

class InputTokenBudgetExceededError extends Error {
  constructor(readonly estimate: TokenPreflightEstimate) {
    super("Conversation exceeds the input token budget.");
    this.name = "InputTokenBudgetExceededError";
  }
}

class UnsupportedContextContentError extends Error {
  constructor() {
    super("Only text and tool messages are supported by token preflight.");
    this.name = "UnsupportedContextContentError";
  }
}

function logRequestMetrics(data: {
  requestId: string;
  chatId: string;
  requestedAt: string;
  startedAt: number;
  estimatedInputTokens: number | null;
  messageTokens?: number | null;
  toolSchemaTokens?: number | null;
  safetyMarginTokens?: number;
  status: "completed" | "aborted" | "failed" | "rejected";
  inputTokens?: number | null;
  outputTokens?: number | null;
  partialOutputTokenEstimate?: number;
  tokenBudgetExceeded?: boolean;
  cumulativeRunTokens?: number;
}) {
  const totalRunTokens =
    data.inputTokens == null && data.outputTokens == null
      ? null
      : (data.inputTokens ?? 0) + (data.outputTokens ?? 0);
  const metrics = {
    requestId: data.requestId,
    chatId: data.chatId,
    requestedAt: data.requestedAt,
    latencyMs: Date.now() - data.startedAt,
    status: data.status,
    estimatedInputTokens: data.estimatedInputTokens,
    messageTokens: data.messageTokens ?? null,
    toolSchemaTokens: data.toolSchemaTokens ?? null,
    safetyMarginTokens: data.safetyMarginTokens ?? null,
    inputTokens: data.inputTokens ?? null,
    outputTokens: data.outputTokens ?? null,
    partialOutputTokenEstimate: data.partialOutputTokenEstimate,
    totalRunTokens,
    maxRunTokens: MAX_RUN_TOKENS,
    tokenBudgetExceeded: data.tokenBudgetExceeded ?? false,
    cumulativeRunTokens: data.cumulativeRunTokens ?? null,
  };
  logStructuredEvent("llm.request.metrics", metrics);
  return metrics;
}

// Mock database helper to simulate saving messages
async function saveMessageToDatabase(data: {
  chatId: string;
  role: string;
  content: string;
  status: "completed" | "cancelled" | "failed";
}) {
  logStructuredEvent("chat.message.persisted", {
    chatId: data.chatId,
    role: data.role,
    status: data.status,
    contentCharacters: data.content.length,
  });
}

export async function GET(req: Request) {
  const chatIdResult = z.string().uuid().safeParse(
    new URL(req.url).searchParams.get("chatId"),
  );
  if (!chatIdResult.success) {
    return Response.json({ error: "A valid chatId is required." }, { status: 400 });
  }

  try {
    const authSession = await auth.api.getSession({ headers: req.headers });
    const session = await getChatSession(
      chatIdResult.data,
      authSession?.user.id ?? null,
    );
    return Response.json(
      session ?? {
        chatId: chatIdResult.data,
        messages: [],
        pendingToolCalls: [],
        stepCount: 0,
        status: "ready",
      },
    );
  } catch (error) {
    logStructuredEvent("chat.session.persistence.error", {
      chatId: chatIdResult.data,
      operation: "load",
      errorType: error instanceof Error ? error.name : typeof error,
    });
    return Response.json(
      { error: "Unable to load the saved chat session." },
      { status: 500 },
    );
  }
}

export async function POST(req: Request) {
  let requestBody: unknown;
  try {
    requestBody = await req.json();
  } catch {
    return Response.json(
      { error: "Request body must be valid JSON." },
      { status: 400 },
    );
  }

  const parsedBody = chatRequestSchema.safeParse(requestBody);
  if (!parsedBody.success) {
    return Response.json(
      { error: "A valid chatId and one chat request are required." },
      { status: 400 },
    );
  }

  const { chatId } = parsedBody.data;
  let userId: string | null;
  try {
    const authSession = await auth.api.getSession({ headers: req.headers });
    userId = authSession?.user.id ?? null;
  } catch (error) {
    logStructuredEvent("chat.session.authentication.error", {
      chatId,
      errorType: error instanceof Error ? error.name : typeof error,
    });
    return Response.json(
      { error: "Unable to verify the current session." },
      { status: 500 },
    );
  }

  let transitionRequest: SessionTransitionRequest;
  if (parsedBody.data.message !== undefined) {
    let messages: UIMessage[];
    try {
      messages = await validateUIMessages<UIMessage>({
        messages: [parsedBody.data.message],
      });
    } catch (error) {
      return Response.json(
        {
          error:
            error instanceof Error
              ? `Invalid chat message: ${error.message}`
              : "Invalid chat message.",
        },
        { status: 400 },
      );
    }

    if (messages.length !== 1) {
      return Response.json(
        { error: "Send exactly one user message." },
        { status: 400 },
      );
    }
    transitionRequest = { type: "message", message: messages[0] };
  } else if (parsedBody.data.approvalResponses) {
    transitionRequest = {
      type: "approval",
      approvalResponses: parsedBody.data.approvalResponses,
    };
  } else {
    return Response.json(
      { error: "Send one user message or tool approval responses." },
      { status: 400 },
    );
  }

  const latestMessage =
    transitionRequest.type === "message"
      ? transitionRequest.message
      : undefined;
  const latestQuestion =
    latestMessage?.role === "user"
      ? latestMessage.parts
          .filter((part) => part.type === "text")
          .map((part) => part.text)
          .join("\n")
          .trim()
      : "";
  const generalMode = parsedBody.data.generalMode === true;
  let documentMode = transitionRequest.type === "message";
  const requestId = randomUUID();
  const startedAt = Date.now();
  const requestedAt = new Date(startedAt).toISOString();

  let session;
  try {
    session = await getChatSession(chatId, userId);
    prepareSessionTransition(
      session,
      transitionRequest,
      validateChatToolInput,
    );
  } catch (error) {
    return Response.json(
      {
        error:
          error instanceof Error
            ? error.message
            : "The saved chat session is not available.",
      },
      { status: 409 },
    );
  }

  let documentQuestion: string | null = null;
  let documentSystemPrompt: string | null = null;
  let documentSources: AnswerCitation[] = [];
  let documentRetrievalTrace: RetrievalTrace | undefined;
  let documentChunks: Awaited<
    ReturnType<typeof retrieveGroundedQuestionWithTrace>
  >["chunks"] = [];
  let documentCoverage: {
    coveredSubQueries: string[];
    uncoveredSubQueries: string[];
  } = { coveredSubQueries: [], uncoveredSubQueries: [] };
  let documentQueryDiagnostics:
    | Awaited<ReturnType<typeof retrieveGroundedQuestionWithTrace>>["subQueryDiagnostics"]
    | undefined;
  let documentAbstain = false;
  if (documentMode) {
    if (!userId) {
      if (generalMode) {
        documentMode = false;
      } else {
        return Response.json(
          { error: "Sign in to ask questions about your documents." },
          { status: 401 },
        );
      }
    } else {
      const parsedQuestion = z
        .string()
        .trim()
        .min(1)
        .max(1_000)
        .safeParse(latestQuestion);
      if (!parsedQuestion.success) {
        return Response.json(
          { error: "Ask a document question of up to 1,000 characters." },
          { status: 400 },
        );
      }
      if (!cleanQuestionForRetrieval(parsedQuestion.data)) {
        return Response.json(
          { error: "Provide a non-empty document question." },
          { status: 400 },
        );
      }

      documentQuestion = parsedQuestion.data;
      try {
        const retrieval = await retrieveGroundedQuestionWithTrace({
          userId,
          query: parsedQuestion.data,
          topK: 5,
          requestId,
          chatId,
          signal: req.signal,
        });
        documentQuestion = retrieval.cleanedQuestion;
        documentChunks = retrieval.chunks;
        documentCoverage = {
          coveredSubQueries: retrieval.coveredSubQueries,
          uncoveredSubQueries: retrieval.uncoveredSubQueries,
        };
        documentQueryDiagnostics = retrieval.subQueryDiagnostics;
        documentRetrievalTrace = retrieval.trace;
        const answerPath = determineAnswerPath(
          retrieval.coveredSubQueries.length,
          generalMode,
        );
        documentAbstain = answerPath === "not-in-document";
        if (answerPath === "general") {
          documentMode = false;
        } else if (answerPath === "document") {
          const answerPrompt = retrieval.answerPrompt;
          documentSystemPrompt = answerPrompt.system;
          documentSources = answerPrompt.sources;
        }
      } catch (error) {
        logStructuredEvent("chat.rag.retrieval.failed", {
          chatId,
          userId,
          errorType: error instanceof Error ? error.name : typeof error,
        });
        return Response.json(
          { error: "Unable to retrieve your documents. Check server logs and retry." },
          { status: 503 },
        );
      }
    }
  }

  if (documentMode) {
    logStructuredEvent("chat.rag.context.prepared", {
      requestId,
      chatId,
      retrievedChunkCount: documentSources.length,
      retrievedChunkIds: documentSources.map((source) => source.chunkId),
      relevanceThresholdPassed: !documentAbstain,
    });
  }

  const documentQuestionText = documentQuestion ?? "";

  let runState;
  try {
    runState = await beginChatRun(
      chatId,
      userId,
      transitionRequest,
      validateChatToolInput,
      async (transition) => {
        const modelMessages: ModelMessage[] = documentMode
          ? [{ role: "user", content: documentQuestionText }]
          : await convertToModelMessages(transition.messages);
        const selection = selectRecentContextWithinBudget({
          messages: modelMessages,
          systemPrompt:
            documentSystemPrompt ??
            (generalMode ? GENERAL_MODE_SYSTEM_PROMPT : CHAT_SYSTEM_PROMPT),
          toolSchemas: documentMode ? [] : CHAT_TOOL_SCHEMAS,
          maxInputTokens: MAX_INPUT_TOKENS,
        });

        if (!selection.estimate) {
          throw new UnsupportedContextContentError();
        }
        if (!selection.messages) {
          throw new InputTokenBudgetExceededError(selection.estimate);
        }

        return {
          messages: selection.messages,
          estimate: selection.estimate,
          droppedMessageCount: selection.droppedMessageCount,
          compactedToolResultCount: selection.compactedToolResultCount,
        };
      },
    );
  } catch (error) {
    if (error instanceof InputTokenBudgetExceededError) {
      const { estimate } = error;
      logRequestMetrics({
        requestId,
        chatId,
        requestedAt,
        startedAt,
        estimatedInputTokens: estimate.estimatedInputTokens,
        messageTokens: estimate.messageTokens,
        toolSchemaTokens: estimate.toolSchemaTokens,
        safetyMarginTokens: estimate.safetyMarginTokens,
        status: "rejected",
      });

      return Response.json(
        {
          error: "The latest conversation turn exceeds the input token budget.",
          estimatedInputTokens: estimate.estimatedInputTokens,
          messageTokens: estimate.messageTokens,
          toolSchemaTokens: estimate.toolSchemaTokens,
          safetyMarginTokens: estimate.safetyMarginTokens,
          maxInputTokens: MAX_INPUT_TOKENS,
        },
        { status: 413 },
      );
    }
    if (error instanceof UnsupportedContextContentError) {
      logRequestMetrics({
        requestId,
        chatId,
        requestedAt,
        startedAt,
        estimatedInputTokens: null,
        status: "rejected",
      });
      return Response.json(
        { error: "Only text and tool messages are supported by token preflight." },
        { status: 400 },
      );
    }
    if (error instanceof DuplicateChatRequestError) {
      return Response.json(
        { error: error.message },
        { status: 409 },
      );
    }

    logStructuredEvent("chat.session.persistence.error", {
      chatId,
      operation: "begin",
      errorType: error instanceof Error ? error.name : typeof error,
    });
    return Response.json(
      {
        error:
          error instanceof Error
            ? error.message
            : "Unable to start the chat session.",
      },
      { status: 409 },
    );
  }

  const trustedMessages = runState.messages;
  const trustedModelMessages = runState.validationResult.messages;
  const estimate = runState.validationResult.estimate;
  const estimatedInputTokens = estimate.estimatedInputTokens;
  if (runState.validationResult.compactedToolResultCount > 0) {
    logStructuredEvent("agent.context.tool_results_compacted", {
      requestId,
      chatId,
      compactedCount: runState.validationResult.compactedToolResultCount,
    });
  }
  if (runState.validationResult.droppedMessageCount > 0) {
    logStructuredEvent("chat.context.recent_turns_selected", {
      requestId,
      chatId,
      droppedMessageCount: runState.validationResult.droppedMessageCount,
      selectedMessageCount: trustedModelMessages.length,
    });
  }
  const tools = documentMode ? undefined : createChatTools(chatId, requestId);
  let completedSteps = runState.stepCount;

  const stream = createUIMessageStream({
    onError: () =>
      "The assistant encountered an unexpected error. Any verified partial results remain above; please try again.",
    execute: async ({ writer }) => {
      let partialResponse = "";
      let documentAnswer = "";
      let documentCitations: AnswerCitation[] = [];
      let documentInputTokens = 0;
      let documentOutputTokens = 0;
      let metricsLogged = false;
      let tokenBudgetExceeded = false;
      let stepLimitExceeded = false;
      let wallClockExceeded = false;
      let toolRepairAttempts = 0;
      let runStopReason: "token-budget" | "step-limit" | "tool-correction-limit" | null =
        null;
      const remainingSteps = Math.max(
        1,
        MAX_TOOL_STEPS - runState.stepCount,
      );
      const wallClockController = new AbortController();
      const remainingWallClockMs = Math.max(
        0,
        MAX_RUN_WALL_CLOCK_MS - (Date.now() - startedAt),
      );
      const wallClockTimer = setTimeout(() => {
        wallClockExceeded = true;
        wallClockController.abort(
          new Error("The agent run exceeded its wall-clock limit."),
        );
      }, remainingWallClockMs);
      const runAbortSignal = AbortSignal.any([
        req.signal,
        wallClockController.signal,
      ]);
      const clearWallClockTimer = () => clearTimeout(wallClockTimer);
      let completedRunTokens = runState.runTokenCount;
      let runNotice = "";
      let runNoticeMessageId: string | undefined;
      const appendRunNotice = (notice: string) => {
        const id = randomUUID();
        runNotice = notice;
        runNoticeMessageId = id;
        if (!documentMode) {
          writer.write({ type: "text-start", id });
          writer.write({ type: "text-delta", id, delta: notice });
          writer.write({ type: "text-end", id });
        }
        partialResponse += notice;
      };
      const sendFinalMetrics = (
        status: "completed" | "aborted" | "failed",
        inputTokens?: number | null,
        outputTokens?: number | null,
      ) => {
        if (metricsLogged) return;
        metricsLogged = true;
        const metrics = logRequestMetrics({
          requestId,
          chatId,
          requestedAt,
          startedAt,
          estimatedInputTokens,
          messageTokens: estimate.messageTokens,
          toolSchemaTokens: estimate.toolSchemaTokens,
          safetyMarginTokens: estimate.safetyMarginTokens,
          status,
          inputTokens,
          outputTokens,
          tokenBudgetExceeded,
          cumulativeRunTokens: completedRunTokens,
          partialOutputTokenEstimate: countTokens(partialResponse),
        });
        writer.write({
          type: "data-token-audit",
          data: metrics,
          transient: true,
        });
      };

      const result = documentAbstain ? null : streamLlm({
        requestId,
        chatId,
        estimatedInputTokens,
        system:
          documentSystemPrompt ??
          (generalMode ? GENERAL_MODE_SYSTEM_PROMPT : CHAT_SYSTEM_PROMPT),
        messages: trustedModelMessages,
        tools,
        toolCallConcurrency: 5,
        stopWhen: [
          ({ steps }) => {
            tokenBudgetExceeded = isRunTokenBudgetExceeded({
              steps,
              previousTokens: runState.runTokenCount,
            });
            if (tokenBudgetExceeded) {
              runStopReason = "token-budget";
              logStructuredEvent("agent.run.token_budget_exceeded", {
                requestId,
                chatId,
                totalRunTokens: getRunTokenTotal({
                  steps,
                  previousTokens: runState.runTokenCount,
                }),
                maxRunTokens: MAX_RUN_TOKENS,
                completedSteps: steps.length,
              });
            }
            stepLimitExceeded =
              steps.length >= remainingSteps &&
              (steps.at(-1)?.toolCalls.length ?? 0) > 0;
            if (stepLimitExceeded && runStopReason === null) {
              runStopReason = "step-limit";
              logStructuredEvent("agent.run.step_limit_exceeded", {
                requestId,
                chatId,
                completedSteps: steps.length,
                maxToolSteps: MAX_TOOL_STEPS,
              });
            }
            if (
              toolRepairAttempts >= MAX_TOOL_REPAIR_ATTEMPTS &&
              runStopReason === null
            ) {
              runStopReason = "tool-correction-limit";
              logStructuredEvent("agent.tool_call.correction_limit_reached", {
                requestId,
                chatId,
                attempts: toolRepairAttempts,
              });
            }
            return (
              tokenBudgetExceeded ||
              stepLimitExceeded ||
              toolRepairAttempts >= MAX_TOOL_REPAIR_ATTEMPTS
            );
          },
        ],
        abortSignal: runAbortSignal,

        repairToolCall: async ({ toolCall, error, tools: availableTools }) => {
          toolRepairAttempts += 1;
          if (toolRepairAttempts > MAX_TOOL_REPAIR_ATTEMPTS) {
            logStructuredEvent("agent.tool_call.repair_exhausted", {
              requestId,
              chatId,
              toolName: toolCall.toolName,
              attempts: toolRepairAttempts,
            });
            return null;
          }

          const knownTools = Object.keys(availableTools).filter(
            (toolName) => toolName !== "report_tool_error",
          );
          const correction = NoSuchToolError.isInstance(error)
            ? `Tool "${error.toolName}" does not exist. Available tools: ${knownTools.join(", ")}.`
            : InvalidToolInputError.isInstance(error)
              ? `Invalid arguments for tool "${error.toolName}". Check its input schema and retry. ${error.message}`
              : "The tool call was invalid. Check the available tool names and input schemas.";
          const message = correction.slice(0, MAX_CORRECTION_MESSAGE_CHARACTERS);
          const exhausted =
            toolRepairAttempts >= MAX_TOOL_REPAIR_ATTEMPTS;
          logStructuredEvent("agent.tool_call.repaired", {
            requestId,
            chatId,
            toolName: toolCall.toolName,
            errorType: NoSuchToolError.isInstance(error)
              ? "unknown-tool"
              : "invalid-input",
            attempt: toolRepairAttempts,
            exhausted,
          });
          return {
            ...toolCall,
            toolName: "report_tool_error",
            input: JSON.stringify({ message, exhausted }),
          };
        },

        onChunk({ chunk }) {
          if (chunk.type === "text-delta") {
            partialResponse += chunk.text;
          }
        },

        onStepEnd(step) {
          completedSteps += 1;
          completedRunTokens +=
            (step.usage.inputTokens ?? 0) + (step.usage.outputTokens ?? 0);
        },

        async onFinish({ text, usage, steps }) {
          clearWallClockTimer();
          completedRunTokens = getRunTokenTotal({
            steps,
            previousTokens: runState.runTokenCount,
          });
          runNotice =
            runStopReason === "token-budget"
              ? "\n\nThis run stopped at its token budget. I can continue if you want to proceed."
              : runStopReason === "step-limit"
                ? "\n\nThis run reached its step limit. I can continue if you want to proceed."
                : runStopReason === "tool-correction-limit"
                  ? "\n\nI could not produce a valid tool call after two corrections. Please rephrase the request."
                  : "";
          if (documentMode) {
            const mapped = mapAnswerCitations(text, documentSources);
            documentAnswer = mapped.answer;
            documentCitations = mapped.citations;
            documentInputTokens = usage.inputTokens ?? 0;
            documentOutputTokens = usage.outputTokens ?? 0;
          }
          if (runNotice) appendRunNotice(runNotice);
          if (!documentMode) {
            sendFinalMetrics(
              runStopReason ? "failed" : "completed",
              usage.inputTokens,
              usage.outputTokens,
            );
            await saveMessageToDatabase({
              chatId,
              role: "assistant",
              content: `${text}${runNotice}`,
              status: runStopReason ? "failed" : "completed",
            });
          }
        },

        async onAbort({ steps }) {
          if (documentMode) {
            const mapped = getCitedDocumentAnswer(
              partialResponse,
              documentSources,
            );
            documentAnswer = mapped.answer;
            documentCitations = mapped.citations;
          }
          clearWallClockTimer();
          completedRunTokens = getRunTokenTotal({
            steps,
            previousTokens: runState.runTokenCount,
          });
          const completedUsage = steps.reduce(
            (total, step) => ({
              inputTokens: total.inputTokens + (step.usage.inputTokens ?? 0),
              outputTokens: total.outputTokens + (step.usage.outputTokens ?? 0),
            }),
            { inputTokens: 0, outputTokens: 0 },
          );
          sendFinalMetrics(
            wallClockExceeded ? "failed" : "aborted",
            steps.length ? completedUsage.inputTokens : null,
            steps.length ? completedUsage.outputTokens : null,
          );

          if (wallClockExceeded) {
            const timeoutNotice = `\n\nThis run reached its ${Math.ceil(
              MAX_RUN_WALL_CLOCK_MS / 1_000,
            )}-second time limit. The text above is partial; tell me whether you want me to continue.`;
            logStructuredEvent("agent.run.wall_clock_exceeded", {
              requestId,
              chatId,
              maxRunWallClockMs: MAX_RUN_WALL_CLOCK_MS,
              partialCharacters: partialResponse.length,
            });
            appendRunNotice(timeoutNotice);
            await saveMessageToDatabase({
              chatId,
              role: "assistant",
              content: partialResponse,
              status: "failed",
            });
          } else if (partialResponse.trim()) {
            await saveMessageToDatabase({
              chatId,
              role: "assistant",
              content: `${partialResponse} [Generation stopped by user]`,
              status: "cancelled",
            });
          }
        },

        onError({ error }) {
          clearWallClockTimer();
          sendFinalMetrics("failed");
          logStructuredEvent("chat.generation.error", {
            requestId,
            chatId,
            errorType: error instanceof Error ? error.name : typeof error,
            errorMessage:
              error instanceof Error ? error.message : undefined,
          });
        },
      });

      if (documentMode) {
        const assistantMessageId = randomUUID();
        let bufferedText = "";
        writer.write({ type: "text-start", id: assistantMessageId });
        try {
          if (documentAbstain) {
            documentAnswer = NO_DOCUMENT_ANSWER;
            documentRetrievalTrace = documentRetrievalTrace
              ? { ...documentRetrievalTrace, answerModelCalled: false }
              : undefined;
          } else if (result) {
            for await (const textDelta of result.textStream) {
              bufferedText += textDelta;
            }

            let mapped = mapAnswerCitations(bufferedText, documentSources);
            if (mapped.citations.length === 0) {
              logStructuredEvent("chat.rag.answer.citation_retry", {
                requestId,
                chatId,
                reason: "document-answer-had-no-valid-citations",
              });
              const strictPrompt = buildDocumentAnswerPrompt(documentChunks, {
                ...documentCoverage,
                strictCitationRetry: true,
              });
              let retryText = "";
              let retryInputTokens = 0;
              let retryOutputTokens = 0;
              const retryResult = streamLlm({
                requestId: randomUUID(),
                chatId,
                estimatedInputTokens: countTokens(
                  `${strictPrompt.system}\n${documentQuestionText}`,
                ),
                system: strictPrompt.system,
                messages: [{ role: "user", content: documentQuestionText }],
                abortSignal: runAbortSignal,
                onFinish({ usage, steps }) {
                  retryInputTokens = usage.inputTokens ?? 0;
                  retryOutputTokens = usage.outputTokens ?? 0;
                  completedRunTokens = getRunTokenTotal({
                    steps,
                    previousTokens: completedRunTokens,
                  });
                },
              });
              for await (const textDelta of retryResult.textStream) {
                retryText += textDelta;
              }
              documentInputTokens += retryInputTokens;
              documentOutputTokens += retryOutputTokens;
              mapped = mapAnswerCitations(retryText, strictPrompt.sources);
            }
            documentCitations = mapped.citations;
            documentAnswer =
              mapped.citations.length > 0 ? mapped.answer : NO_DOCUMENT_ANSWER;
          } else {
            throw new Error("Document answer generation was not started.");
          }

          sendFinalMetrics(
            runStopReason ? "failed" : "completed",
            documentInputTokens,
            documentOutputTokens,
          );
          await saveMessageToDatabase({
            chatId,
            role: "assistant",
            content: `${documentAnswer || NO_DOCUMENT_ANSWER}${runNotice}`,
            status: runStopReason ? "failed" : "completed",
          });

          const answerSource = {
            mode: documentCitations.length > 0 ? "document" as const : "not-in-document" as const,
            label:
              documentCitations.length > 0
                ? "Document sources are listed below."
                : "No document source used.",
          };
          const queryDiagnosticsPart = documentQueryDiagnostics
            ? [{
                type: "data-document-query-diagnostics" as const,
                data: documentQueryDiagnostics,
              }]
            : [];
          writer.write({
            type: "text-delta",
            id: assistantMessageId,
            delta: `${documentAnswer || NO_DOCUMENT_ANSWER}${runNotice}`,
          });
          writer.write({
            type: "data-answer-source",
            data: answerSource,
          });
          if (documentCitations.length > 0) {
            writer.write({
              type: "data-document-citations",
              data: documentCitations,
            });
          }
          if (documentQueryDiagnostics) {
            writer.write({
              type: "data-document-query-diagnostics",
              data: documentQueryDiagnostics,
            });
          }
          if (documentRetrievalTrace) {
            writer.write({
              type: "data-document-retrieval-trace",
              data: documentRetrievalTrace,
            });
          }
          writer.write({ type: "text-end", id: assistantMessageId });

          const assistantParts: UIMessage["parts"] = [
            { type: "text", text: `${documentAnswer || NO_DOCUMENT_ANSWER}${runNotice}` },
            { type: "data-answer-source", data: answerSource },
            ...queryDiagnosticsPart,
            ...(documentCitations.length > 0
              ? [{
                  type: "data-document-citations" as const,
                  data: documentCitations,
                }]
              : []),
            ...(documentRetrievalTrace
              ? [{
                  type: "data-document-retrieval-trace" as const,
                  data: documentRetrievalTrace,
                }]
              : []),
          ];
          await finishChatRun({
            chatId,
            userId,
            messages: [
              ...trustedMessages,
              {
                id: assistantMessageId,
                role: "assistant",
                parts: assistantParts,
              },
            ],
            stepCount: completedSteps,
            runTokenCount: completedRunTokens,
          });
          clearWallClockTimer();
        } catch (error) {
          clearWallClockTimer();
          try {
            await finishChatRun({
              chatId,
              userId,
              messages: trustedMessages,
              stepCount: completedSteps,
              runTokenCount: completedRunTokens,
            });
          } catch (checkpointError) {
            logStructuredEvent("chat.session.persistence.error", {
              chatId,
              operation: "checkpoint",
              errorType:
                checkpointError instanceof Error
                  ? checkpointError.name
                  : typeof checkpointError,
            });
          }
          throw error;
        }
        return;
      }

      if (!result) {
        throw new Error("Chat generation was not started.");
      }

      const generalSourcePart = generalMode
        ? [{
            type: "data-answer-source" as const,
            data: {
              mode: "general" as const,
              label: "No document source used.",
            },
          }]
        : [];
      const generalDiagnosticsPart = generalMode && documentQueryDiagnostics
        ? [{
            type: "data-document-query-diagnostics" as const,
            data: documentQueryDiagnostics,
          }]
        : [];
      const generalTracePart = generalMode && documentRetrievalTrace
        ? [{
            type: "data-document-retrieval-trace" as const,
            data: { ...documentRetrievalTrace, answerModelCalled: false },
          }]
        : [];
      const generalMetadataParts = [
        ...generalSourcePart,
        ...generalDiagnosticsPart,
        ...generalTracePart,
      ];

      if (generalSourcePart[0]) {
        writer.write({
          type: generalSourcePart[0].type,
          data: generalSourcePart[0].data,
        });
      }
      if (generalDiagnosticsPart[0]) {
        writer.write({
          type: generalDiagnosticsPart[0].type,
          data: generalDiagnosticsPart[0].data,
        });
      }
      if (generalTracePart[0]) {
        writer.write({
          type: generalTracePart[0].type,
          data: generalTracePart[0].data,
        });
      }

      writer.merge(
        toUIMessageStream({
          stream: result.stream,
          tools,
          originalMessages: trustedMessages,
          onError: () =>
            "The assistant encountered an unexpected error. Any verified partial results remain above; please try again.",
          async onEnd({ messages: completedMessages }) {
            try {
              let checkpointMessages = completedMessages;
              if (generalMetadataParts.length > 0) {
                checkpointMessages = completedMessages.map((message, index) => {
                  if (
                    index !== completedMessages.length - 1 ||
                    message.role !== "assistant"
                  ) {
                    return message;
                  }
                  const parts = [...message.parts];
                  for (const metadataPart of generalMetadataParts) {
                    if (!parts.some((part) => part.type === metadataPart.type)) {
                      parts.push(metadataPart);
                    }
                  }
                  return {
                    ...message,
                    parts,
                  };
                });
              }
              const finalMessages =
                runNoticeMessageId &&
                !checkpointMessages.some(
                  (message) => message.id === runNoticeMessageId,
                )
                  ? [
                      ...checkpointMessages,
                      {
                        id: runNoticeMessageId,
                        role: "assistant" as const,
                        parts: [{ type: "text" as const, text: runNotice }],
                      },
                    ]
                  : checkpointMessages;
              await finishChatRun({
                chatId,
                userId,
                messages: finalMessages,
                stepCount: completedSteps,
                runTokenCount: completedRunTokens,
              });
            } catch (error) {
              logStructuredEvent("chat.session.persistence.error", {
                chatId,
                operation: "checkpoint",
                errorType: error instanceof Error ? error.name : typeof error,
              });
              throw error;
            }
          },
        }),
      );
    },
  });

  return createUIMessageStreamResponse({ stream });
}