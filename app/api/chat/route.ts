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
import { DatabaseError } from "pg";
import { auth } from "@/lib/auth";
import { deriveStageElapsedMs, withRequestTrace } from "@/lib/request-traces";
import {
  getProviderErrorDetails,
  getProviderRetryAfterMs,
  isProviderRateLimitError,
  LLM_MAX_OUTPUT_TOKENS,
  logStructuredEvent,
  ProviderRateLimitError,
  PROVIDER_RATE_LIMIT_MESSAGE,
  streamLlm,
} from "@/lib/llm";
import {
  CHAT_TOOL_INSTRUCTIONS,
  CHAT_TOOL_SCHEMAS,
  buildMixedDocumentWeatherInstructions,
  buildMixedDocumentWeatherTaskMessage,
  createChatTools,
  getMissingDemoOrderUpdateId,
  getRequiredInitialToolChoice,
  getRequiredMixedDocumentWeatherToolChoice,
  validateChatToolInput,
} from "@/lib/chat-tools";
import { resolveApprovalResume } from "@/lib/chat-approval-resume";
import {
  beginChatRun,
  ChatSessionRunningError,
  deleteChatSession,
  DuplicateChatRequestError,
  finishChatRun,
  getChatSession,
  prepareSessionTransitionWithStore,
  releaseFailedChatRun,
  type SessionTransitionRequest,
} from "@/lib/chat-session-store";
import type { OrderApprovalSnapshot } from "@/lib/order-store";
import {
  getRunTokenTotal,
  isRunTokenBudgetExceeded,
  MAX_RUN_TOKENS,
  MAX_RUN_WALL_CLOCK_MS,
  MAX_TOOL_REPAIR_ATTEMPTS,
  MAX_TOOL_STEPS,
} from "@/lib/chat-tool-config";
import {
  DEFAULT_GROQ_INPUT_TOKEN_BUDGET,
  selectRecentContextWithinBudget,
  TOKEN_PREFLIGHT_SAFETY_MARGIN,
  type TokenPreflightEstimate,
} from "@/lib/token-preflight";
import {
  GENERAL_MODE_INSTRUCTIONS,
  SYSTEM_PROMPTS,
} from "@/lib/prompts";
import {
  getGeneralAnswerFallback,
  getSearchDocsCitations,
  getNoOpUpdateCompletion,
  getToolResultFallbackForCompletion,
  type ToolResultForFallback,
} from "@/lib/chat-response";
import {
  buildUnverifiedDocumentAnswer,
  buildDocumentAnswerPrompt,
  DOCUMENT_NOT_COVERED_ANSWER,
  DOCUMENT_ANSWER_FAILURE_MESSAGE,
  DOCUMENT_ANSWER_TIMEOUT_MESSAGE,
  getCitedDocumentAnswer,
  hasUncitedFactualStatements,
  mapAnswerCitations,
  NO_DOCUMENT_ANSWER,
  type AnswerCitation,
} from "@/lib/rag/answer";
import { retrieveGroundedQuestionWithTrace } from "@/lib/rag/grounded-retrieval";
import { getChatTestOverrides } from "@/lib/chat-test-context";
import {
  determineAnswerPath,
  DOCUMENT_RELEVANCE_THRESHOLD,
  shouldVerifyDocumentCitations,
  shouldUseGeneralFallback,
} from "@/lib/rag/grounding";
import type { RetrievalTrace } from "@/lib/rag/retrieval-trace";
import {
  classifyQuestionIntent,
  cleanQuestionForRetrieval,
  getMixedDocumentWeatherQuestion,
  shouldRetrieveDocuments,
} from "@/lib/rag/experimental";

export const maxDuration = 30; // Max execution time for serverless deployment

function isDatabaseFailure(error: unknown) {
  return error instanceof DatabaseError ||
    (error instanceof Error && "code" in error &&
      typeof error.code === "string" && error.code.startsWith("ECONN"));
}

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
const GENERAL_MODE_SYSTEM_PROMPT = `${CHAT_SYSTEM_PROMPT}\n\n${GENERAL_MODE_INSTRUCTIONS}`;
const DOCUMENT_CITATION_RETRY_TIMEOUT_MS = 4_000;
const DOCUMENT_CITATION_RETRY_MAX_OUTPUT_TOKENS = 768;
const DEFAULT_INPUT_TOKEN_BUDGET = 120_000;
const configuredGroqInputTokenBudget = Number(
  process.env.GROQ_MAX_INPUT_TOKENS ?? DEFAULT_GROQ_INPUT_TOKEN_BUDGET,
);
const GROQ_INPUT_TOKEN_BUDGET =
  Number.isInteger(configuredGroqInputTokenBudget) &&
  configuredGroqInputTokenBudget > 0
    ? Math.min(
        configuredGroqInputTokenBudget,
        MAX_CONTEXT_TOKENS -
          LLM_MAX_OUTPUT_TOKENS -
          TOKEN_PREFLIGHT_SAFETY_MARGIN,
      )
    : DEFAULT_GROQ_INPUT_TOKEN_BUDGET;
const configuredInputTokenBudget = Number(
  process.env.MAX_INPUT_TOKENS ?? DEFAULT_INPUT_TOKEN_BUDGET,
);
const MAX_INPUT_TOKENS =
  Number.isInteger(configuredInputTokenBudget) && configuredInputTokenBudget > 0
    ? Math.min(
        configuredInputTokenBudget,
        GROQ_INPUT_TOKEN_BUDGET,
        MAX_CONTEXT_TOKENS -
          LLM_MAX_OUTPUT_TOKENS -
          TOKEN_PREFLIGHT_SAFETY_MARGIN,
      )
    : Math.min(DEFAULT_INPUT_TOKEN_BUDGET, GROQ_INPUT_TOKEN_BUDGET);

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
    if (!authSession?.user.id) {
      return Response.json({ error: "Sign in to use chat." }, { status: 401 });
    }
    const session = await getChatSession(
      chatIdResult.data,
      authSession.user.id,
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

export async function DELETE(req: Request) {
  const chatIdResult = z.string().uuid().safeParse(
    new URL(req.url).searchParams.get("chatId"),
  );
  if (!chatIdResult.success) {
    return Response.json(
      { error: "A valid chatId is required." },
      { status: 400 },
    );
  }

  let userId: string;
  try {
    const authSession = await auth.api.getSession({ headers: req.headers });
    if (!authSession?.user.id) {
      return Response.json({ error: "Sign in to use chat." }, { status: 401 });
    }
    userId = authSession.user.id;
  } catch (error) {
    logStructuredEvent("chat.session.authentication.error", {
      chatId: chatIdResult.data,
      operation: "delete",
      errorType: error instanceof Error ? error.name : typeof error,
    });
    return Response.json(
      { error: "Unable to verify the current session." },
      { status: 500 },
    );
  }

  try {
    await deleteChatSession(chatIdResult.data, userId);
    logStructuredEvent("chat.session.deleted", {
      chatId: chatIdResult.data,
    });
    return Response.json({ ok: true });
  } catch (error) {
    if (error instanceof ChatSessionRunningError) {
      return Response.json(
        { error: error.message },
        { status: 409 },
      );
    }

    logStructuredEvent("chat.session.persistence.error", {
      chatId: chatIdResult.data,
      operation: "delete",
      errorType: error instanceof Error ? error.name : typeof error,
    });
    return Response.json(
      { error: "Unable to delete the saved conversation." },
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
  let userId: string;
  try {
    const authSession = await auth.api.getSession({ headers: req.headers });
    if (!authSession?.user.id) {
      return Response.json({ error: "Sign in to use chat." }, { status: 401 });
    }
    userId = authSession.user.id;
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

  const requestId = randomUUID();
  return withRequestTrace(requestId, userId, async () => {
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
  const planningStartedAt = Date.now();
  if (transitionRequest.type === "message") {
    logStructuredEvent("chat.planning.started", {
      requestId,
      chatId,
      originalQuestion: latestQuestion,
    });
  }
  const mixedDocumentWeatherQuestion =
    transitionRequest.type === "message"
      ? getMixedDocumentWeatherQuestion(latestQuestion)
      : null;
  const questionIntent =
    transitionRequest.type === "message"
      ? classifyQuestionIntent(latestQuestion)
      : { intent: "ambiguous" as const, reason: "ambiguous" as const };
  const cleanedLatestQuestion = cleanQuestionForRetrieval(latestQuestion);
  if (transitionRequest.type === "message" &&
      mixedDocumentWeatherQuestion !== null) {
    logStructuredEvent("chat.planning.completed", {
      requestId,
      chatId,
      latencyMs: deriveStageElapsedMs(planningStartedAt),
      intent: questionIntent.intent,
      deferredForRetrieval: false,
      mixedIntent: true,
    });
  }
  // Intent is the primary routing signal. Ambiguous questions prefer document
  // retrieval; retrieval failure must not silently convert them to general mode.
  let documentMode =
    transitionRequest.type === "message" &&
    shouldRetrieveDocuments(questionIntent.intent) &&
    mixedDocumentWeatherQuestion === null;
  if (transitionRequest.type === "message" &&
      !documentMode &&
      mixedDocumentWeatherQuestion === null) {
    logStructuredEvent("chat.planning.completed", {
      requestId,
      chatId,
      latencyMs: deriveStageElapsedMs(planningStartedAt),
      intent: questionIntent.intent,
      deferredForRetrieval: false,
    });
    logStructuredEvent("chat.retrieval.skipped", {
      requestId,
      chatId,
      reason: mixedDocumentWeatherQuestion
        ? "mixed-intent-tool-routing"
        : questionIntent.intent === "general"
          ? "general-intent"
          : "tool-or-conversational-request",
    });
  }
  const startedAt = planningStartedAt;
  const requestedAt = new Date(startedAt).toISOString();
  if (transitionRequest.type === "message") {
    logStructuredEvent("chat.question.intent", {
      requestId,
      chatId,
      originalQuestion: latestQuestion,
      cleanedQuestion: cleanedLatestQuestion,
      intent: questionIntent.intent,
      reason: questionIntent.reason,
      generalFallbackEnabled: generalMode,
      selectedMode: mixedDocumentWeatherQuestion
        ? "mixed-document-weather"
        : questionIntent.intent,
      routingRule:
        mixedDocumentWeatherQuestion
          ? "mixed-document-weather-tool-orchestration"
          : questionIntent.intent === "document"
          ? "document-intent-use-rag"
          : questionIntent.intent === "general"
            ? "general-intent-skip-rag"
            : "ambiguous-intent-prefer-document-retrieval",
    });
    if (mixedDocumentWeatherQuestion) {
      logStructuredEvent("chat.question.routing", {
        requestId,
        chatId,
        originalQuestion: latestQuestion,
        cleanedQuestion: cleanedLatestQuestion,
        intent: questionIntent.intent,
        selectedMode: "mixed-document-weather",
        reason: "document-search-and-weather-tool-required",
        documentQuestion: mixedDocumentWeatherQuestion.documentQuestion,
        weatherLocation: mixedDocumentWeatherQuestion.weatherLocation,
      });
    }
  }

  let session;
  try {
    session = await getChatSession(chatId, userId);
    await prepareSessionTransitionWithStore(
      session,
      transitionRequest,
      validateChatToolInput,
    );
  } catch (error) {
    if (isDatabaseFailure(error)) {
      logStructuredEvent("chat.session.persistence.error", {
        chatId,
        operation: "preflight",
        errorType: error instanceof Error ? error.name : typeof error,
      });
      return Response.json({ error: "The saved chat session is not available." }, { status: 500 });
    }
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

  let documentSystemPrompt: string | null = null;
  let documentSources: AnswerCitation[] = [];
  let documentRetrievalTrace: RetrievalTrace | undefined;
  let documentChunks: Awaited<ReturnType<typeof import("@/lib/chat-tools").searchDocs>>["results"] = [];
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

      let retrievalStartedAt: number | null = null;
      try {
        const captured: {
          retrieval?: Awaited<ReturnType<typeof retrieveGroundedQuestionWithTrace>>;
        } = {};
        const documentTool = createChatTools(chatId, requestId, {
          userId,
          documentSearchMaxResults: 5,
          documentSearchTimeoutMs: null,
          maxToolOutputTokens: null,
          searchDocuments: async (input) => {
            const retrieval = await retrieveGroundedQuestionWithTrace({
              ...input,
              intent: questionIntent.intent,
              planningStartedAtMs: planningStartedAt,
            });
            captured.retrieval = retrieval;
            return { chunks: retrieval.chunks };
          },
        }).search_docs;
        const toolInput = { query: parsedQuestion.data, top_k: 5 };
        if (!documentTool.execute) throw new Error("Document search tool is unavailable.");
        retrievalStartedAt = Date.now();
        const toolOutput = await documentTool.execute(toolInput, {
          toolCallId: randomUUID(),
          messages: [],
          abortSignal: req.signal,
          context: {},
        });
        const retrievalLatencyMs = Math.max(
          0,
          Date.now() - retrievalStartedAt,
        );
        const retrievedChunks = (captured.retrieval?.trace.promptChunks ?? [])
          .map((candidate) => {
            const fused = captured.retrieval?.trace.fusedCandidates.find(
              (item) => item.chunkId === candidate.chunkId,
            );
            const vector = captured.retrieval?.trace.vectorCandidates.find(
              (item) => item.chunkId === candidate.chunkId,
            );
            return {
              chunkId: candidate.chunkId,
              pageNumber: candidate.pageNumber,
              score:
                fused?.rrfScore ??
                fused?.similarity ??
                vector?.similarity ??
                null,
            };
          });
        logStructuredEvent("chat.rag.retrieval.completed", {
          requestId,
          chatId,
          latencyMs: retrievalLatencyMs,
          retrievedChunkCount: captured.retrieval?.chunks.length ?? 0,
          retrievedChunks,
          status: captured.retrieval?.chunks.length ? "completed" : "empty",
        });
        getChatTestOverrides()?.onDocumentToolResult?.({
          tool: "search_docs",
          input: toolInput,
          output: toolOutput,
        });
        if (!("ok" in toolOutput) || toolOutput.ok !== true || !("results" in toolOutput) ||
            !Array.isArray(toolOutput.results) || !captured.retrieval) {
          throw new Error("Document search tool failed.");
        }
        const retrieval = captured.retrieval;
        documentChunks = toolOutput.results;
        documentCoverage = {
          coveredSubQueries: retrieval.coveredSubQueries,
          uncoveredSubQueries: retrieval.uncoveredSubQueries,
        };
        documentQueryDiagnostics = retrieval.subQueryDiagnostics;
        documentRetrievalTrace = retrieval.trace;
        const answerPath = determineAnswerPath(
          retrieval.coveredSubQueries.length,
          questionIntent.intent,
          generalMode,
        );
        logStructuredEvent("chat.question.routing", {
          requestId,
          chatId,
          originalQuestion: latestQuestion,
          cleanedQuestion: retrieval.cleanedQuestion,
          intent: questionIntent.intent,
          selectedMode: answerPath,
          decompositionAttempted: retrieval.decompositionAttempted,
          subQueryCount: retrieval.subQueries.length,
          coveredSubQueryCount: retrieval.coveredSubQueries.length,
          uncoveredSubQueryCount: retrieval.uncoveredSubQueries.length,
          reason:
            answerPath === "document"
              ? "retrieval-passed-threshold"
              : answerPath === "general"
                ? "general-intent-or-explicit-general-fallback"
                : "no-sub-query-passed-threshold-not-in-document",
          coverageThreshold: DOCUMENT_RELEVANCE_THRESHOLD,
        });
        documentAbstain =
          answerPath === "not-in-document" ||
          (answerPath === "document" &&
            !shouldVerifyDocumentCitations(retrieval.coveredSubQueries.length));
        if (answerPath === "general") {
          documentMode = false;
        } else if (answerPath === "document") {
          const answerPrompt = buildDocumentAnswerPrompt(documentChunks, documentCoverage);
          documentSystemPrompt = answerPrompt.system;
          documentSources = answerPrompt.sources;
        }
      } catch (error) {
        const retrievalLatencyMs =
          retrievalStartedAt === null
            ? null
            : Math.max(0, Date.now() - retrievalStartedAt);
        logStructuredEvent("chat.rag.retrieval.failed", {
          requestId,
          chatId,
          originalQuestion: latestQuestion,
          cleanedQuestion: cleanedLatestQuestion,
          selectedMode: "error",
          status: "failed",
          latencyMs: retrievalLatencyMs,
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

  const documentQuestionText = latestQuestion;
  const modelSystemPrompt =
    documentSystemPrompt ??
    (mixedDocumentWeatherQuestion
      ? `${CHAT_SYSTEM_PROMPT}\n\n${buildMixedDocumentWeatherInstructions()}`
      : generalMode || questionIntent.intent === "general"
        ? GENERAL_MODE_SYSTEM_PROMPT
        : CHAT_SYSTEM_PROMPT);
  const modelToolSchemas = documentMode ? [] : CHAT_TOOL_SCHEMAS;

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
        if (mixedDocumentWeatherQuestion) {
          modelMessages.push({
            role: "user",
            content: buildMixedDocumentWeatherTaskMessage(
              mixedDocumentWeatherQuestion.documentQuestion,
              mixedDocumentWeatherQuestion.weatherLocation,
            ),
          });
        }
        const selection = selectRecentContextWithinBudget({
          messages: modelMessages,
          systemPrompt: modelSystemPrompt,
          toolSchemas: modelToolSchemas,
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
      transitionRequest.type === "approval"
        ? async (transition, validation, client) => {
            const approvedOrderUpdates = new Map(
              (transition.pendingToolCalls ?? [])
                .filter((call) => call.toolName === "update_record" && call.orderSnapshot)
                .map((call) => [call.toolCallId, {
                  approvalId: call.approvalId,
                  snapshot: call.orderSnapshot!,
                }] as const),
            );
            const approvalTools = createChatTools(chatId, requestId, {
              userId,
              approvedOrderUpdates,
              approvalTransaction: client,
            });
            const approval = await resolveApprovalResume({
              messages: transition.messages,
              tools: approvalTools,
              modelMessages: validation.messages,
              requestId,
              chatId,
              abortOnExecutionError: true,
            });
            const assistantMessageId = randomUUID();
            return {
              result: { ...approval, assistantMessageId },
              messages: [
                ...approval.messages,
                {
                  id: assistantMessageId,
                  role: "assistant",
                  parts: [{ type: "text", text: approval.answer }],
                },
              ],
            };
          }
        : undefined,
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
    if (error instanceof DatabaseError && error.code === "23505" &&
        error.constraint === "chat_agent_sessions_pkey") {
      return Response.json({ error: "Unable to start the chat session." }, { status: 409 });
    }
    if (isDatabaseFailure(error)) {
      logStructuredEvent("chat.session.persistence.error", {
        chatId,
        operation: "begin",
        errorType: error instanceof Error ? error.name : typeof error,
      });
      return Response.json({ error: "Unable to start the chat session." }, { status: 500 });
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
      estimatedInputTokens,
      maxInputTokens: MAX_INPUT_TOKENS,
    });
  }
  const orderSnapshots = new Map<string, OrderApprovalSnapshot>();
  const tools = documentMode
    ? undefined
    : createChatTools(chatId, requestId, {
        userId,
        onOrderApproval: (toolCallId, snapshot) => orderSnapshots.set(toolCallId, snapshot),
      });

  if (transitionRequest.type === "approval") {
    try {
      const approvalResult = runState.approvalResult;
      if (!approvalResult) throw new Error("The approval result is missing.");
      const assistantMessageId = approvalResult.assistantMessageId;
      await saveMessageToDatabase({
        chatId,
        role: "assistant",
        content: approvalResult.answer,
        status: "completed",
      });
      logStructuredEvent("chat.approval.resume.completed", {
        requestId,
        chatId,
        resolvedCallCount: approvalResult.calls.length,
        deniedCallCount: approvalResult.calls.filter(
          (call) => call.outcome === "denied",
        ).length,
        failedCallCount: approvalResult.calls.filter(
          (call) => call.outcome === "error",
        ).length,
      });

      const approvalStream = createUIMessageStream({
        originalMessages: trustedMessages,
        execute: async ({ writer }) => {
          for (const call of approvalResult.calls) {
            if (call.outcome === "denied") {
              writer.write({
                type: "tool-output-denied",
                toolCallId: call.toolCallId,
              });
            } else if (call.outcome === "available") {
              writer.write({
                type: "tool-output-available",
                toolCallId: call.toolCallId,
                output: call.output,
              });
            } else {
              writer.write({
                type: "tool-output-error",
                toolCallId: call.toolCallId,
                errorText: call.errorText,
              });
            }
          }

          writer.write({ type: "text-start", id: assistantMessageId });
          writer.write({
            type: "text-delta",
            id: assistantMessageId,
            delta: approvalResult.answer,
          });
          writer.write({ type: "text-end", id: assistantMessageId });
        },
      });

      return createUIMessageStreamResponse({ stream: approvalStream });
    } catch (error) {
      logStructuredEvent("chat.approval.resume.failed", {
        requestId,
        chatId,
        errorType: error instanceof Error ? error.name : typeof error,
      });
      return Response.json(
        {
          error:
            "Unable to complete the approval decision. Refresh the conversation and check its saved status before retrying.",
        },
        { status: 500 },
      );
    }
  }

  const runMessageId = transitionRequest.message.id;
  const finishRun = async (
    input: Omit<Parameters<typeof finishChatRun>[0], "runMessageId">,
  ) => {
    try {
      await finishChatRun({ ...input, runMessageId });
    } catch (error) {
      try {
        await releaseFailedChatRun(chatId, userId, runMessageId);
      } catch (cleanupError) {
        logStructuredEvent("chat.session.persistence.error", {
          chatId,
          operation: "release",
          errorType: cleanupError instanceof Error ? cleanupError.name : typeof cleanupError,
        });
      }
      throw error;
    }
  };

  let usedDocumentSearchSources = false;
  let completedSteps = runState.stepCount;

  const stream = createUIMessageStream({
    onError: (error) => {
      const serviceError = isProviderRateLimitError(error)
        ? PROVIDER_RATE_LIMIT_MESSAGE
        : "The assistant encountered an unexpected error. Any verified partial results remain above; please try again.";
      return documentMode
        ? serviceError
        : getGeneralAnswerFallback(latestQuestion, serviceError);
    },
    execute: async ({ writer }) => {
      let partialResponse = "";
      let generalModelText = "";
      let documentAnswer = "";
      let documentCitations: AnswerCitation[] = [];
      let documentAnswerUnverified = false;
      let documentAnswerFailed = false;
      let documentModelError: unknown;
      let documentModelFailed = false;
      let documentAnswerModelCalled = false;
      let generalModelFailed = false;
      let generalModelFailureMessage: string | undefined;
      let generalFailureResponseWritten = false;
      let generalModelFinalAnswer = false;
      let generalModelCalled = false;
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
      const maxRunWallClockMs =
        getChatTestOverrides()?.maxRunWallClockMs ?? MAX_RUN_WALL_CLOCK_MS;
      const remainingWallClockMs = Math.max(
        0,
        maxRunWallClockMs - (Date.now() - startedAt),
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
      let latestAgentStepNumber = 1;
      let latestStepEstimatedInputTokens = estimatedInputTokens;
      let toolResultFallbackLogged = false;
      const successfulToolResults = new Map<string, ToolResultForFallback>();
      let documentSearchStatus: "pending" | "success" | "empty" | "failed" =
        "pending";
      let weatherStatus: "pending" | "success" | "failed" = "pending";
      let mixedDocumentCitations: ReturnType<typeof getSearchDocsCitations> = [];
      let mixedAnswerSource:
        | {
            mode: "document" | "not-in-document" | "error";
            label: string;
          }
        | undefined;
      const writeGeneralResponse = (message: string) => {
        const responseId = randomUUID();
        writer.write({ type: "text-start", id: responseId });
        writer.write({
          type: "text-delta",
          id: responseId,
          delta: message,
        });
        writer.write({ type: "text-end", id: responseId });
        partialResponse += message;
      };
      const writeGeneralFailureResponse = (message: string) => {
        if (generalFailureResponseWritten) return;
        generalFailureResponseWritten = true;
        writeGeneralResponse(message);
      };
      const logToolResultFallbackUsed = (
        fallback: string,
        reason: string,
        finishReason?: string,
      ) => {
        if (toolResultFallbackLogged) return;
        toolResultFallbackLogged = true;
        logStructuredEvent("agent.tool_result.fallback_used", {
          requestId,
          chatId,
          tools: [
            ...new Set(
              [...successfulToolResults.values()]
                .filter((result) =>
                  fallback.includes(`**${result.toolName}**`),
                )
                .map((result) => result.toolName),
            ),
          ],
          reason,
          finishReason,
          agentStepNumber: latestAgentStepNumber,
        });
      };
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

      const missingOrderId = await getMissingDemoOrderUpdateId(
        latestQuestion,
        questionIntent.intent === "tool",
      );
      if (missingOrderId) {
        const answer = `Order ${missingOrderId} was not found.`;
        const assistantMessageId = randomUUID();
        const source = {
          mode: "general" as const,
          label:
            "No document source used; this answer may use general knowledge or verified tools.",
        };
        writer.write({ type: "text-start", id: assistantMessageId });
        writer.write({
          type: "text-delta",
          id: assistantMessageId,
          delta: answer,
        });
        writer.write({ type: "text-end", id: assistantMessageId });
        partialResponse += answer;
        writer.write({
          type: "data-answer-source",
          data: source,
        });
        sendFinalMetrics("completed");
        await finishRun({
          chatId,
          userId,
          messages: [
            ...trustedMessages,
            {
              id: assistantMessageId,
              role: "assistant",
              parts: [
                { type: "text", text: answer },
                { type: "data-answer-source", data: source },
              ],
            },
          ],
          stepCount: completedSteps,
          runTokenCount: completedRunTokens,
          orderSnapshots,
        });
        await saveMessageToDatabase({
          chatId,
          role: "assistant",
          content: answer,
          status: "completed",
        });
        logStructuredEvent("chat.update.missing_record.completed", {
          requestId,
          chatId,
          recordId: missingOrderId,
          approvalRequested: false,
          approvalResumeEntered: false,
        });
        logStructuredEvent("chat.question.completed", {
          requestId,
          chatId,
          originalQuestion: latestQuestion,
          cleanedQuestion: cleanedLatestQuestion,
          intent: questionIntent.intent,
          selectedMode: "tool",
          answerModelCalled: false,
          citationCount: 0,
          status: "completed",
          latencyMs: Date.now() - startedAt,
        });
        clearWallClockTimer();
        return;
      }

      const result = documentAbstain ? null : streamLlm({
        requestId,
        chatId,
        modelPurpose: "answer",
        providerRetryBudgetMs: remainingWallClockMs,
        estimatedInputTokens,
        system: modelSystemPrompt,
        messages: trustedModelMessages,
        tools,
        prepareStep: async ({ messages, stepNumber }) => {
          latestAgentStepNumber = stepNumber + 1;
          const selection = selectRecentContextWithinBudget({
            messages,
            systemPrompt: modelSystemPrompt,
            toolSchemas: modelToolSchemas,
            maxInputTokens: MAX_INPUT_TOKENS,
          });
          logStructuredEvent("agent.context.preflight", {
            requestId,
            chatId,
            step: latestAgentStepNumber,
            messagesBefore: messages.length,
            messagesAfter: selection.messages?.length ?? 0,
            droppedMessages: selection.droppedMessageCount,
            compactedToolResults: selection.compactedToolResultCount,
            estimatedInputTokens:
              selection.estimate?.estimatedInputTokens ?? null,
            messageTokens: selection.estimate?.messageTokens ?? null,
            toolSchemaTokens: selection.estimate?.toolSchemaTokens ?? null,
            maxInputTokens: MAX_INPUT_TOKENS,
            toolAlreadySucceeded: successfulToolResults.size > 0,
            decision: selection.messages ? "continue" : "fail",
          });
          if (selection.estimate) {
            latestStepEstimatedInputTokens =
              selection.estimate.estimatedInputTokens;
          }
          if (!selection.estimate) {
            throw new UnsupportedContextContentError();
          }
          if (!selection.messages) {
            throw new InputTokenBudgetExceededError(selection.estimate);
          }
          const requiredToolChoice = getRequiredInitialToolChoice(
            latestQuestion,
            questionIntent.intent === "tool",
            stepNumber,
          );
          const mixedToolChoice = mixedDocumentWeatherQuestion
            ? getRequiredMixedDocumentWeatherToolChoice(stepNumber)
            : undefined;
          const selectedToolChoice = mixedToolChoice ?? requiredToolChoice;
          if (selectedToolChoice) {
            logStructuredEvent("chat.tool_choice.required", {
              requestId,
              chatId,
              toolName: selectedToolChoice.toolName,
              step: stepNumber + 1,
            });
          }
          return {
            messages: selection.messages,
            ...(selectedToolChoice ? { toolChoice: selectedToolChoice } : {}),
          };
        },
        getStepDiagnostics: () => ({
          agentStepNumber: latestAgentStepNumber,
          toolAlreadySucceeded: successfulToolResults.size > 0,
          estimatedInputTokens: latestStepEstimatedInputTokens,
        }),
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
            if (!documentMode) generalModelText += chunk.text;
          } else if (chunk.type === "tool-result") {
            successfulToolResults.set(chunk.toolCallId, {
              toolCallId: chunk.toolCallId,
              toolName: chunk.toolName,
              output: chunk.output,
            });
            if (
              mixedDocumentWeatherQuestion &&
              chunk.toolName === "search_docs" &&
              chunk.output !== null &&
              typeof chunk.output === "object" &&
              "ok" in chunk.output
            ) {
              const output = chunk.output as {
                ok: boolean;
                results?: unknown[];
              };
              documentSearchStatus =
                output.ok && Array.isArray(output.results)
                  ? output.results.length > 0
                    ? "success"
                    : "empty"
                  : "failed";
            } else if (
              mixedDocumentWeatherQuestion &&
              chunk.toolName === "get_weather" &&
              chunk.output !== null &&
              typeof chunk.output === "object" &&
              "ok" in chunk.output
            ) {
              weatherStatus =
                (chunk.output as { ok: boolean }).ok ? "success" : "failed";
            }
            if (
              chunk.toolName === "search_docs" &&
              chunk.output !== null &&
              typeof chunk.output === "object" &&
              "ok" in chunk.output &&
              chunk.output.ok === true &&
              "results" in chunk.output &&
              Array.isArray(chunk.output.results) &&
              chunk.output.results.some(
                (source: unknown) =>
                  source !== null &&
                  typeof source === "object" &&
                  "source_id" in source,
              )
            ) {
              usedDocumentSearchSources = true;
            }
          } else if (
            mixedDocumentWeatherQuestion &&
            chunk.type === "tool-error"
          ) {
            if (chunk.toolName === "search_docs") {
              documentSearchStatus = "failed";
            } else if (chunk.toolName === "get_weather") {
              weatherStatus = "failed";
            }
          }
        },

        onStepEnd(step) {
          completedSteps += 1;
          completedRunTokens +=
            (step.usage.inputTokens ?? 0) + (step.usage.outputTokens ?? 0);
        },

        async onFinish({ text, usage, steps, finishReason }) {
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
          if (mixedDocumentWeatherQuestion) {
            mixedDocumentCitations = getSearchDocsCitations(
              [...successfulToolResults.values()],
              text,
            );
            mixedAnswerSource = {
              mode:
                documentSearchStatus === "success"
                  ? "document"
                  : documentSearchStatus === "failed"
                    ? "error"
                    : "not-in-document",
              label:
                documentSearchStatus === "success"
                  ? "Document citations are listed below; weather uses the live weather tool."
                  : documentSearchStatus === "failed"
                    ? "Document search failed; weather was handled independently."
                    : "No matching document passages were found; weather was handled independently.",
            };
            writer.write({
              type: "data-answer-source",
              data: mixedAnswerSource,
            });
            if (mixedDocumentCitations.length > 0) {
              writer.write({
                type: "data-document-citations",
                data: mixedDocumentCitations,
              });
            }
            logStructuredEvent("chat.mixed_intent.completed", {
              requestId,
              chatId,
              documentSearchStatus,
              documentCitationCount: mixedDocumentCitations.length,
              weatherStatus,
              status:
                documentSearchStatus === "success" &&
                weatherStatus === "success"
                  ? "completed"
                  : "partial",
            });
          }
          if (documentMode) {
            const mapped = mapAnswerCitations(text, documentSources);
            documentAnswer = mapped.answer;
            documentCitations = mapped.citations;
            documentInputTokens = usage.inputTokens ?? 0;
            documentOutputTokens = usage.outputTokens ?? 0;
          }
          if (runNotice) appendRunNotice(runNotice);
          if (!documentMode) {
            const pendingApprovalToolNames = steps.flatMap((step) => {
              const toolNames: string[] = [];
              for (const part of step.content) {
                if (
                  part.type === "tool-approval-request" &&
                  part.isAutomatic !== true
                ) {
                  toolNames.push(part.toolCall.toolName);
                }
              }
              return toolNames;
            });
            if (pendingApprovalToolNames.length > 0) {
              sendFinalMetrics(
                "completed",
                usage.inputTokens,
                usage.outputTokens,
              );
              logStructuredEvent("chat.approval.requested", {
                requestId,
                chatId,
                toolNames: pendingApprovalToolNames,
              });
              return;
            }

            const modelResponseText = text.trim() || generalModelText.trim();
            const noOpCompletion = getNoOpUpdateCompletion({
              results: [...successfulToolResults.values()],
              modelText: modelResponseText,
              finishReason,
            });
            if (noOpCompletion !== null) {
              logStructuredEvent("chat.update.noop.completed", {
                requestId,
                chatId,
                toolNames: ["update_record"],
                approvalRequested: false,
                approvalResumeEntered: false,
                status: "completed",
                latencyMs: Date.now() - startedAt,
              });
            }
            if (noOpCompletion !== null) {
              writeGeneralResponse(
                modelResponseText
                  ? `\n\n${noOpCompletion.answer}`
                  : noOpCompletion.answer,
              );
            }
            const completionText = noOpCompletion?.text ?? modelResponseText;
            const toolResultFallback = getToolResultFallbackForCompletion({
              results: [...successfulToolResults.values()],
              modelText: completionText,
              finishReason,
            });
            const modelProducedFinalAnswer =
              (Boolean(modelResponseText) && toolResultFallback === null) ||
              (noOpCompletion !== null && !generalModelFailed);
            generalModelFinalAnswer = modelProducedFinalAnswer;
            if (!partialResponse.trim() && modelProducedFinalAnswer) {
              partialResponse = completionText;
            }
            if (generalModelFailed || !modelProducedFinalAnswer) {
              const serviceError =
                generalModelFailureMessage ??
                toolResultFallback ??
                getGeneralAnswerFallback(
                  latestQuestion,
                  generalModelFailed
                    ? "The assistant encountered an unexpected error. Please try again."
                    : undefined,
                );
              if (toolResultFallback && !generalModelFailureMessage) {
                logToolResultFallbackUsed(
                  toolResultFallback,
                  "no-final-answer",
                  finishReason,
                );
              }
              writeGeneralFailureResponse(serviceError);
              sendFinalMetrics("failed");
              await saveMessageToDatabase({
                chatId,
                role: "assistant",
                content: `${completionText}${runNotice}`,
                status: "failed",
              });
              if (transitionRequest.type === "message") {
                logStructuredEvent("chat.question.completed", {
                  requestId,
                  chatId,
                  originalQuestion: latestQuestion,
                  cleanedQuestion: cleanedLatestQuestion,
                  intent: questionIntent.intent,
                  selectedMode: mixedDocumentWeatherQuestion
                    ? "mixed-document-weather"
                    : "general",
                  answerModelCalled: generalModelCalled,
                  citationCount: mixedDocumentCitations.length,
                  status: "failed",
                  latencyMs: Date.now() - startedAt,
                });
              }
            } else {
              sendFinalMetrics(
                runStopReason ? "failed" : "completed",
                usage.inputTokens,
                usage.outputTokens,
              );
              await saveMessageToDatabase({
                chatId,
                role: "assistant",
                content: `${partialResponse}${runNotice}`,
                status: runStopReason ? "failed" : "completed",
              });
              if (transitionRequest.type === "message") {
                logStructuredEvent("chat.question.completed", {
                  requestId,
                  chatId,
                  originalQuestion: latestQuestion,
                  cleanedQuestion: cleanedLatestQuestion,
                  intent: questionIntent.intent,
                  selectedMode: mixedDocumentWeatherQuestion
                    ? "mixed-document-weather"
                    : "general",
                  answerModelCalled: generalModelCalled,
                  citationCount: mixedDocumentCitations.length,
                  status: runStopReason ? "failed" : "completed",
                  latencyMs: Date.now() - startedAt,
                });
              }
            }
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
          if (transitionRequest.type === "message") {
            logStructuredEvent("chat.question.completed", {
              requestId,
              chatId,
              originalQuestion: latestQuestion,
              cleanedQuestion: cleanedLatestQuestion,
              intent: questionIntent.intent,
              selectedMode: documentMode ? "document" : "general",
              answerModelCalled: documentAnswerModelCalled,
              citationCount: documentCitations.length,
              status: wallClockExceeded ? "failed" : "aborted",
              latencyMs: Date.now() - startedAt,
            });
          }

          if (wallClockExceeded) {
            const timeoutNotice = `\n\nThis run reached its ${Math.ceil(
              maxRunWallClockMs / 1_000,
            )}-second time limit. The text above is partial; tell me whether you want me to continue.`;
            logStructuredEvent("agent.run.wall_clock_exceeded", {
              requestId,
              chatId,
              maxRunWallClockMs,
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
          if (documentMode) {
            documentModelError = error;
            documentModelFailed = true;
          } else {
            if (!generalModelFinalAnswer) generalModelFailed = true;
            const toolResultFallback = generalModelFinalAnswer
              ? null
              : getToolResultFallbackForCompletion({
                  results: [...successfulToolResults.values()],
                  modelText: "",
                  finishReason: "error",
                });
            const serviceError =
              generalModelFinalAnswer
                ? undefined
                : toolResultFallback ??
                  getGeneralAnswerFallback(
                    latestQuestion,
                    error instanceof InputTokenBudgetExceededError
                      ? "The conversation and tool results exceed the model input budget. Please ask a narrower follow-up."
                      : isProviderRateLimitError(error)
                        ? PROVIDER_RATE_LIMIT_MESSAGE
                        : "The assistant encountered an unexpected error. Please try again.",
                  );
            if (serviceError) {
              generalModelFailureMessage = serviceError;
              writeGeneralFailureResponse(serviceError);
            }
            if (toolResultFallback) {
              logToolResultFallbackUsed(
                toolResultFallback,
                "continuation-error",
              );
            }
          }
          sendFinalMetrics("failed");
          logStructuredEvent("chat.generation.error", {
            requestId,
            chatId,
            errorType: error instanceof Error ? error.name : typeof error,
            ...getProviderErrorDetails(error),
            retryAfterMs:
              error instanceof ProviderRateLimitError
                ? error.retryAfterMs
                : getProviderRetryAfterMs(error),
            remainingRequestBudgetMs:
              error instanceof ProviderRateLimitError
                ? error.remainingBudgetMs
                : undefined,
            agentStepNumber: latestAgentStepNumber,
            toolAlreadySucceeded: successfulToolResults.size > 0,
            estimatedInputTokens: latestStepEstimatedInputTokens,
            mode: documentMode ? "document" : "general",
          });
        },
      });
      documentAnswerModelCalled = result !== null;
      generalModelCalled = result !== null && !documentMode;

      if (documentMode) {
        const assistantMessageId = randomUUID();
        let bufferedText = "";
        writer.write({ type: "text-start", id: assistantMessageId });
        try {
          if (documentAbstain) {
            documentAnswer = DOCUMENT_NOT_COVERED_ANSWER;
            logStructuredEvent("chat.rag.answer.not_covered", {
              requestId,
              chatId,
              originalQuestion: latestQuestion,
              reason: "no-sub-query-passed-threshold",
              coveredSubQueryCount: documentCoverage.coveredSubQueries.length,
              coverageThreshold: DOCUMENT_RELEVANCE_THRESHOLD,
              answerModelCalled: false,
            });
            documentRetrievalTrace = documentRetrievalTrace
              ? { ...documentRetrievalTrace, answerModelCalled: false }
              : undefined;
          } else if (result) {
            documentAnswerModelCalled = true;
            documentRetrievalTrace = documentRetrievalTrace
              ? { ...documentRetrievalTrace, answerModelCalled: true }
              : undefined;
            let answerError = documentModelError;
            let answerStreamFailed = documentModelFailed;
            try {
              for await (const textDelta of result.textStream) {
                bufferedText += textDelta;
              }
            } catch (error) {
              if (req.signal.aborted) throw error;
              answerStreamFailed = true;
              answerError = error;
            }
            if (req.signal.aborted) {
              throw answerError ?? req.signal.reason ?? new Error("Chat request aborted.");
            }

            const answerTimedOut =
              wallClockExceeded ||
              (answerError instanceof Error &&
                ["AbortError", "TimeoutError"].includes(answerError.name));
            const answerRateLimited =
              isProviderRateLimitError(answerError);
            if (answerStreamFailed || wallClockExceeded) {
              documentAnswerFailed = true;
              documentAnswer = answerTimedOut
                ? DOCUMENT_ANSWER_TIMEOUT_MESSAGE
                : answerRateLimited
                  ? PROVIDER_RATE_LIMIT_MESSAGE
                  : DOCUMENT_ANSWER_FAILURE_MESSAGE;
              logStructuredEvent("chat.rag.answer.failed", {
                requestId,
                chatId,
                reason: answerTimedOut
                  ? "timeout"
                  : answerRateLimited
                    ? "rate-limit"
                    : "provider-failure",
                errorType:
                  answerError instanceof Error
                    ? answerError.name
                    : answerError === undefined
                      ? undefined
                      : typeof answerError,
              });
            } else {
              let mapped = mapAnswerCitations(bufferedText, documentSources);
              let bestUnverifiedAnswer = mapped.answer || bufferedText.trim();
              let retryTimedOut = false;
              let retryRateLimited = false;
              let retryFailure: "timeout" | "rate-limit" | "unverified" =
                "unverified";

              if (
                shouldVerifyDocumentCitations(
                  documentCoverage.coveredSubQueries.length,
                ) &&
                (
                  mapped.citations.length === 0 ||
                  !mapped.answer.trim() ||
                  mapped.answer.trim() === NO_DOCUMENT_ANSWER ||
                  hasUncitedFactualStatements(mapped.answer)
                )
              ) {
                logStructuredEvent("chat.rag.answer.citation_retry", {
                  requestId,
                  chatId,
                  reason: mapped.citations.length > 0 &&
                    hasUncitedFactualStatements(mapped.answer)
                    ? "document-answer-had-uncited-statements"
                    : "document-answer-had-no-valid-citations",
                  timeoutMs: DOCUMENT_CITATION_RETRY_TIMEOUT_MS,
                  maxOutputTokens: DOCUMENT_CITATION_RETRY_MAX_OUTPUT_TOKENS,
                });
                const strictPrompt = buildDocumentAnswerPrompt(documentChunks, {
                  ...documentCoverage,
                  strictCitationRetry: true,
                });
                const retryRequestId = randomUUID();
                const retryController = new AbortController();
                const retryTimer = setTimeout(
                  () =>
                    retryController.abort(
                      new Error("Citation retry exceeded its time budget."),
                    ),
                  DOCUMENT_CITATION_RETRY_TIMEOUT_MS,
                );
                let retryText = "";
                let retryInputTokens = 0;
                let retryOutputTokens = 0;
                let retryError: unknown;
                let retryStreamFailed = false;
                try {
                  const retryResult = streamLlm({
                    requestId: retryRequestId,
                    chatId,
                    modelPurpose: "answer",
                    providerRetryBudgetMs:
                      DOCUMENT_CITATION_RETRY_TIMEOUT_MS,
                    estimatedInputTokens: countTokens(
                      `${strictPrompt.system}\n${documentQuestionText}`,
                    ),
                    maxOutputTokens: DOCUMENT_CITATION_RETRY_MAX_OUTPUT_TOKENS,
                    system: strictPrompt.system,
                    messages: [{ role: "user", content: documentQuestionText }],
                    abortSignal: AbortSignal.any([
                      runAbortSignal,
                      retryController.signal,
                    ]),
                    onFinish({ usage, steps }) {
                      retryInputTokens = usage.inputTokens ?? 0;
                      retryOutputTokens = usage.outputTokens ?? 0;
                      completedRunTokens = getRunTokenTotal({
                        steps,
                        previousTokens: completedRunTokens,
                      });
                    },
                    onError({ error }) {
                      retryError = error;
                      retryStreamFailed = true;
                    },
                  });
                  for await (const textDelta of retryResult.textStream) {
                    retryText += textDelta;
                  }
                  if (req.signal.aborted) {
                    throw req.signal.reason ?? new Error("Chat request aborted.");
                  }
                } catch (error) {
                  if (req.signal.aborted) throw error;
                  retryStreamFailed = true;
                  retryError = error;
                } finally {
                  clearTimeout(retryTimer);
                }
                documentInputTokens += retryInputTokens;
                documentOutputTokens += retryOutputTokens;
                retryTimedOut =
                  retryController.signal.aborted ||
                  wallClockExceeded ||
                  (retryError instanceof Error &&
                    ["AbortError", "TimeoutError"].includes(retryError.name));
                retryRateLimited = isProviderRateLimitError(retryError);
                retryFailure = retryTimedOut
                  ? "timeout"
                  : retryRateLimited
                    ? "rate-limit"
                    : "unverified";
                const retryFailed = retryStreamFailed || retryTimedOut;
                const retryMapped = mapAnswerCitations(
                  retryText,
                  strictPrompt.sources,
                );
                if (
                  !retryFailed &&
                  retryMapped.citations.length > 0 &&
                  retryMapped.answer.trim() &&
                  retryMapped.answer.trim() !== NO_DOCUMENT_ANSWER &&
                  !hasUncitedFactualStatements(retryMapped.answer)
                ) {
                  mapped = retryMapped;
                } else {
                  bestUnverifiedAnswer ||=
                    retryMapped.answer || retryText.trim();
                  logStructuredEvent("chat.rag.answer.citation_retry_failed", {
                    requestId,
                    retryRequestId,
                    chatId,
                    reason: retryTimedOut
                      ? "timeout"
                      : retryRateLimited
                        ? "rate-limit"
                        : retryError
                        ? "provider-failure"
                        : retryMapped.citations.length > 0 &&
                            hasUncitedFactualStatements(retryMapped.answer)
                          ? "uncited-statements"
                        : "no-valid-citations",
                    errorType:
                      retryError instanceof Error
                        ? retryError.name
                        : retryError === undefined
                          ? undefined
                          : typeof retryError,
                    retryCharacters: retryText.length,
                  });
                }
              }

              if (mapped.answer.trim() === NO_DOCUMENT_ANSWER) {
                mapped = { answer: "", citations: [] };
              }
              documentCitations = mapped.citations;
              if (documentCitations.length > 0 && mapped.answer.trim() &&
                  !hasUncitedFactualStatements(mapped.answer)) {
                documentAnswer = mapped.answer;
              } else {
                documentCitations = [];
                const unverifiedAnswer = buildUnverifiedDocumentAnswer(
                  bestUnverifiedAnswer,
                  retryFailure,
                );
                if (unverifiedAnswer) {
                  documentAnswer = unverifiedAnswer;
                  documentAnswerUnverified = true;
                } else {
                  documentAnswerFailed = true;
                  documentAnswer = retryTimedOut
                    ? DOCUMENT_ANSWER_TIMEOUT_MESSAGE
                    : retryRateLimited
                      ? PROVIDER_RATE_LIMIT_MESSAGE
                      : DOCUMENT_ANSWER_FAILURE_MESSAGE;
                  logStructuredEvent("chat.rag.answer.failed", {
                    requestId,
                    chatId,
                    reason: retryTimedOut
                      ? "citation-retry-timeout-without-answer"
                      : retryRateLimited
                        ? "citation-retry-rate-limit-without-answer"
                        : "no-verifiable-answer",
                  });
                }
              }
            }
          } else {
            documentAnswerFailed = true;
            documentAnswer = DOCUMENT_ANSWER_FAILURE_MESSAGE;
            logStructuredEvent("chat.rag.answer.failed", {
              requestId,
              chatId,
              reason: "generation-not-started",
            });
          }

          let generalFallbackUsed = false;
          if (
            !documentAnswerFailed &&
            !documentAnswerUnverified &&
            shouldUseGeneralFallback(
              questionIntent.intent,
              generalMode,
              documentCitations.length,
            )
          ) {
            logStructuredEvent("chat.rag.general_fallback", {
              requestId,
              chatId,
              reason: "document-answer-had-no-valid-citations-after-retry",
              relevanceThresholdPassed: !documentAbstain,
            });
            let generalAnswer = "";
            let fallbackInputTokens = 0;
            let fallbackOutputTokens = 0;
            let fallbackError: unknown;
            let fallbackFailed = false;
            try {
              documentAnswerModelCalled = true;
              const fallbackResult = streamLlm({
                requestId: randomUUID(),
                chatId,
                modelPurpose: "answer",
                providerRetryBudgetMs: Math.max(
                  0,
                  startedAt + maxRunWallClockMs - Date.now(),
                ),
                estimatedInputTokens: countTokens(
                  `${GENERAL_MODE_SYSTEM_PROMPT}\n${documentQuestionText}`,
                ),
                system: GENERAL_MODE_SYSTEM_PROMPT,
                messages: [{ role: "user", content: documentQuestionText }],
                abortSignal: runAbortSignal,
                onFinish({ usage, steps }) {
                  fallbackInputTokens = usage.inputTokens ?? 0;
                  fallbackOutputTokens = usage.outputTokens ?? 0;
                  completedRunTokens = getRunTokenTotal({
                    steps,
                    previousTokens: completedRunTokens,
                  });
                },
                onError({ error }) {
                  fallbackError = error;
                  fallbackFailed = true;
                },
              });
              for await (const textDelta of fallbackResult.textStream) {
                generalAnswer += textDelta;
              }
            } catch (error) {
              if (req.signal.aborted) throw error;
              fallbackFailed = true;
              fallbackError = error;
            }
            documentInputTokens += fallbackInputTokens;
            documentOutputTokens += fallbackOutputTokens;
            const fallbackTimedOut =
              wallClockExceeded ||
              (fallbackError instanceof Error &&
                ["AbortError", "TimeoutError"].includes(fallbackError.name));
            const fallbackRateLimited =
              isProviderRateLimitError(fallbackError);
            if (fallbackFailed || !generalAnswer.trim()) {
              documentAnswerFailed = true;
              documentAnswer = fallbackTimedOut
                ? DOCUMENT_ANSWER_TIMEOUT_MESSAGE
                : fallbackRateLimited
                  ? PROVIDER_RATE_LIMIT_MESSAGE
                  : DOCUMENT_ANSWER_FAILURE_MESSAGE;
              logStructuredEvent("chat.rag.answer.failed", {
                requestId,
                chatId,
                reason: fallbackTimedOut
                  ? "timeout"
                  : fallbackRateLimited
                    ? "rate-limit"
                    : "general-fallback-failed",
                errorType:
                  fallbackError instanceof Error
                    ? fallbackError.name
                    : fallbackError === undefined
                      ? undefined
                      : typeof fallbackError,
              });
            } else {
              documentAnswer = generalAnswer.trim();
              documentCitations = [];
              generalFallbackUsed = true;
            }
          }

          const finalDocumentAnswer =
            documentAnswer || DOCUMENT_ANSWER_FAILURE_MESSAGE;
          const finalAnswerPath = documentAnswerFailed
            ? "error"
            : documentAnswerUnverified
              ? "unverified"
              : generalFallbackUsed
                ? "general"
                : documentCitations.length > 0
                  ? "document"
                  : "not-in-document";
          logStructuredEvent("chat.rag.answer.completed", {
            requestId,
            chatId,
            originalQuestion: latestQuestion,
            intent: questionIntent.intent,
            answerPath: finalAnswerPath,
            answerModelCalled: documentAnswerModelCalled,
            citationCount: documentCitations.length,
            status:
              documentAnswerFailed || runStopReason ? "failed" : "completed",
            latencyMs: Date.now() - startedAt,
          });
          sendFinalMetrics(
            documentAnswerFailed || runStopReason ? "failed" : "completed",
            documentInputTokens,
            documentOutputTokens,
          );
          await saveMessageToDatabase({
            chatId,
            role: "assistant",
            content: `${finalDocumentAnswer}${runNotice}`,
            status:
              documentAnswerFailed || runStopReason ? "failed" : "completed",
          });

          const answerSource = {
            mode: finalAnswerPath === "error"
              ? "error" as const
              : finalAnswerPath === "unverified"
                ? "unverified" as const
                : finalAnswerPath === "general"
              ? "general" as const
              : finalAnswerPath === "document"
                ? "document" as const
                : "not-in-document" as const,
            label:
              documentAnswerFailed
                ? finalDocumentAnswer
                : documentAnswerUnverified
                  ? "Document context used, but citations could not be verified."
                  : generalFallbackUsed
                ? "No document source used; this is a general-knowledge answer."
                : documentCitations.length > 0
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
            delta: `${finalDocumentAnswer}${runNotice}`,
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
            { type: "text", text: `${finalDocumentAnswer}${runNotice}` },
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
          await finishRun({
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
            await finishRun({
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

      const generalSourcePart =
        generalMode || questionIntent.intent === "general"
        ? [{
            type: "data-answer-source" as const,
            data: {
              mode: "general" as const,
              label: usedDocumentSearchSources
                ? "Document sources retrieved by search_docs are shown in its tool results; this answer may also use general knowledge."
                : "No document source used; this answer may use general knowledge or verified tools.",
            },
          }]
        : [];
      const generalDiagnosticsPart =
        (generalMode || questionIntent.intent === "general") &&
        documentQueryDiagnostics
        ? [{
            type: "data-document-query-diagnostics" as const,
            data: documentQueryDiagnostics,
          }]
        : [];
      const generalTracePart =
        (generalMode || questionIntent.intent === "general") &&
        documentRetrievalTrace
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
          onError: (error) => {
            if (
              !documentMode &&
              (generalFailureResponseWritten ||
                generalModelFinalAnswer ||
              getToolResultFallbackForCompletion({
                results: [...successfulToolResults.values()],
                modelText: "",
                finishReason: "error",
              }) !== null)
            ) {
              return "";
            }
            const serviceError = isProviderRateLimitError(error)
              ? PROVIDER_RATE_LIMIT_MESSAGE
              : "The assistant encountered an unexpected error. Any verified partial results remain above; please try again.";
            return documentMode
              ? serviceError
              : getGeneralAnswerFallback(latestQuestion, serviceError);
          },
          async onEnd({ messages: completedMessages }) {
            try {
              let checkpointMessages = completedMessages;
              if (
                generalMetadataParts.length > 0 ||
                mixedAnswerSource ||
                mixedDocumentCitations.length > 0
              ) {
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
                  if (
                    mixedAnswerSource &&
                    !parts.some((part) => part.type === "data-answer-source")
                  ) {
                    parts.push({
                      type: "data-answer-source",
                      data: mixedAnswerSource,
                    });
                  }
                  if (
                    mixedDocumentCitations.length > 0 &&
                    !parts.some(
                      (part) => part.type === "data-document-citations",
                    )
                  ) {
                    parts.push({
                      type: "data-document-citations",
                      data: mixedDocumentCitations,
                    });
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
              await finishRun({
                chatId,
                userId,
                messages: finalMessages,
                stepCount: completedSteps,
                runTokenCount: completedRunTokens,
                orderSnapshots,
              });
            } catch (error) {
              logStructuredEvent("chat.session.persistence.error", {
                chatId,
                operation: "checkpoint",
                errorType: error instanceof Error ? error.name : typeof error,
              });
              writer.write({
                type: "error",
                errorText:
                  "The response could not be confirmed as saved. Check your chat history before continuing.",
              });
            }
          },
        }),
      );
    },
  });

  return createUIMessageStreamResponse({ stream });
  });
}