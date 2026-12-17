import { randomUUID } from "node:crypto";
import { tool } from "ai";
import { z } from "zod";
import { logStructuredEvent } from "@/lib/llm";
import { getRuntimeLogs } from "@/lib/runtime-logs";
import { fetchCurrentWeather } from "@/lib/weather";
import type { RagSearchChunk } from "@/lib/rag/search";
import {
  calculate,
  DEMO_ORDER_STATUSES,
  getRecord,
  getCurrentTime,
  getOrderDetails,
  listRecords,
  searchNotes,
  searchRefundPolicy,
  simulateRefund,
  withOrderDatabase,
} from "@/lib/agent-tools";
import { createOrderStore, type OrderApprovalSnapshot, type OrderStore } from "@/lib/order-store";
import { getChatTestOverrides } from "@/lib/chat-test-context";
import type { PoolClient } from "pg";
import {
  createAgentToolExecutor,
  getToolFaultInjectorFromEnv,
} from "@/lib/agent-tool-executor";
import { requiresChatToolApproval } from "@/lib/chat-tool-risk";

export const CHAT_TOOL_INSTRUCTIONS = [
  "For a request that needs tools, start with a short, user-facing plan of up to three steps; before each later tool call, briefly state the next action and adapt it to the results so far.",
  "Do not reveal private chain-of-thought. If no tool is needed, answer directly. If the available tools or data cannot fulfill the request, say so clearly instead of guessing or repeating calls.",
  "Use get_time for the current system timestamp.",
  "Use calculator for arithmetic instead of estimating.",
  "Use search_notes when the user asks about saved notes.",
  "Use search_docs only when the user asks about their uploaded documents. Cite exact source_id values returned by search_docs for claims based on those excerpts. An empty result means no matching chunks were found; a failed search means the documents could not be searched, not that they lack the answer.",
  "Use get_record and list_records to inspect the available demo order records.",
  "When the user explicitly requests a supported change to a demo order, call update_record immediately. Do not ask them to type approval in chat: the app will show its Approve/Reject card for a real change. An identical patch is a no-op and needs no approval; explain that no update was necessary. Do not claim a change happened unless the tool reports changed=true.",
  "Use get_weather when the user asks for current weather. If it returns ok=false, explain the error and do not invent weather data.",
  "For a question asking both about uploaded documents and current weather, search only the document-related question with search_docs, call get_weather for the requested location, and answer both parts. Cite document claims with exact source_id values; use only the weather tool result for weather claims. Report one tool's failure without discarding the other result.",
  "Use get_recent_usage when the user asks about token usage or recent request performance. This reads only this chat's locally captured usage events.",
  "For refund questions, search_refund_policy first, then get_order_details. Only call refund_order after confirming the order meets the policy. refund_order is simulated and always requires explicit human approval through the app's Approve/Reject card; do not ask for approval in chat.",
].join(" ");

const timeInputSchema = z.object({});
const calculatorInputSchema = z.object({
  expression: z.string().trim().min(1).max(256).describe("Arithmetic using numbers, parentheses, +, -, *, and /"),
});
const searchNotesInputSchema = z.object({
  query: z.string().trim().min(1).max(120).describe("A keyword or phrase to find in saved notes"),
});
const weatherInputSchema = z.object({
  location: z.string().trim().min(1).max(120).describe("City and optionally country, such as Pune, IN"),
  units: z.enum(["metric", "imperial"]).default("metric"),
});

const usageInputSchema = z.object({
  limit: z.number().int().min(1).max(10).default(5),
});

const refundPolicyInputSchema = z.object({
  query: z.string().trim().min(1).max(120).describe("Refund policy detail to look up"),
});
const orderInputSchema = z.object({
  orderId: z.string().trim().min(1).max(32).describe("Order identifier, such as 123"),
});
const searchDocsInputSchema = z.object({
  query: z.string().trim().min(1).max(1_000).describe("Focused search query about uploaded documents"),
  top_k: z.number().int().min(1).max(3).default(3).describe("Maximum number of matching chunks to return"),
});
const recordInputSchema = z.object({
  record_id: z.string().trim().min(1).max(32).describe("Demo record identifier, such as 123"),
});
const listRecordsInputSchema = z.object({
  status: z.enum(DEMO_ORDER_STATUSES).optional().describe("Optional order status filter"),
});
const updateRecordInputSchema = z.object({
  record_id: z.string().trim().min(1).max(32).describe("Demo record identifier"),
  patch: z.object({
    status: z.enum(DEMO_ORDER_STATUSES).optional(),
    opened: z.boolean().optional(),
  }).strict().refine(
    (patch) => patch.status !== undefined || patch.opened !== undefined,
    "Provide at least one supported field to update.",
  ),
}).strict();
const refundInputSchema = z.object({
  orderId: z.string().trim().min(1).max(32).describe("Order identifier"),
  amount: z.number().positive().max(1_000_000).describe("Refund amount in INR"),
});
const toolCallErrorInputSchema = z.object({
  message: z.string().trim().min(1).max(1_200),
  exhausted: z.boolean().default(false),
});

export const CHAT_TOOL_INPUT_SCHEMAS = {
  get_time: timeInputSchema,
  calculator: calculatorInputSchema,
  search_notes: searchNotesInputSchema,
  search_docs: searchDocsInputSchema,
  get_weather: weatherInputSchema,
  get_recent_usage: usageInputSchema,
  search_refund_policy: refundPolicyInputSchema,
  get_order_details: orderInputSchema,
  get_record: recordInputSchema,
  list_records: listRecordsInputSchema,
  update_record: updateRecordInputSchema,
  refund_order: refundInputSchema,
  report_tool_error: toolCallErrorInputSchema,
};

export const CHAT_TOOL_SCHEMAS = [
  {
    name: "get_time",
    description: "Get the current system timestamp in ISO 8601 format.",
    inputSchema: z.toJSONSchema(timeInputSchema),
  },
  {
    name: "calculator",
    description: "Evaluate a basic arithmetic expression.",
    inputSchema: z.toJSONSchema(calculatorInputSchema),
  },
  {
    name: "search_notes",
    description: "Search the local hardcoded notes dictionary.",
    inputSchema: z.toJSONSchema(searchNotesInputSchema),
  },
  {
    name: "search_docs",
    description:
      "Search only the authenticated user's uploaded document chunks with the existing hybrid retriever and return source IDs for citations.",
    inputSchema: z.toJSONSchema(searchDocsInputSchema),
  },
  {
    name: "get_weather",
    description: "Get current weather for a city using OpenWeather.",
    inputSchema: z.toJSONSchema(weatherInputSchema),
  },
  {
    name: "get_recent_usage",
    description:
      "Summarize recent token usage and response latency for this chat from the app's local runtime logs.",
    inputSchema: z.toJSONSchema(usageInputSchema),
  },
  {
    name: "search_refund_policy",
    description: "Search the demo refund policy before making a refund decision.",
    inputSchema: z.toJSONSchema(refundPolicyInputSchema),
  },
  {
    name: "get_order_details",
    description: "Fetch details for a demo order.",
    inputSchema: z.toJSONSchema(orderInputSchema),
  },
  {
    name: "get_record",
    description:
      "Read one record from the in-memory demo order fixture; this is not a persistent database lookup.",
    inputSchema: z.toJSONSchema(recordInputSchema),
  },
  {
    name: "list_records",
    description:
      "List in-memory demo order records, optionally filtered by order status; this is not a persistent database query.",
    inputSchema: z.toJSONSchema(listRecordsInputSchema),
  },
  {
    name: "update_record",
    description:
      "Propose a narrowly scoped status/opened update to a demo order. Changes require explicit human approval.",
    inputSchema: z.toJSONSchema(updateRecordInputSchema),
  },
  {
    name: "refund_order",
    description:
      "Simulate a refund for an eligible demo order. This action always requires human approval and never issues a real payment.",
    inputSchema: z.toJSONSchema(refundInputSchema),
  },
  {
    name: "report_tool_error",
    description:
      "Internal recovery tool used to return a validation correction to the model. Never use it for user requests.",
    inputSchema: z.toJSONSchema(toolCallErrorInputSchema),
  },
];

export type ChatDocumentSearchInput =
  Parameters<
    typeof import("@/lib/rag/retrieve").retrieveDocumentChunksWithTrace
  >[0];
export type ChatDocumentSearch = (
  input: ChatDocumentSearchInput,
) => Promise<{ chunks: RagSearchChunk[] }>;

const defaultChatDocumentSearch: ChatDocumentSearch = async (input) => {
  const { retrieveDocumentChunksWithTrace } = await import("@/lib/rag/retrieve");
  return retrieveDocumentChunksWithTrace(input);
};

export async function searchDocs(
  input: ChatDocumentSearchInput,
  searchDocuments: ChatDocumentSearch = defaultChatDocumentSearch,
) {
  const { chunks } = await searchDocuments(input);
  return {
    ok: true as const,
    query: input.query,
    results: chunks.map((chunk) => ({
      source_id: chunk.chunk_id,
      chunk_id: chunk.chunk_id,
      document_id: chunk.document_id,
      source_file: chunk.source_file,
      page_number: chunk.page_number,
      section_title: chunk.section_title,
      content: chunk.content,
      similarity: chunk.similarity,
    })),
  };
}

export function createChatTools(
  chatId: string,
  requestId?: string,
  options: {
    userId?: string | null;
    searchDocuments?: ChatDocumentSearch;
    weatherLookup?: typeof fetchCurrentWeather;
    documentSearchMaxResults?: 3 | 5;
    documentSearchTimeoutMs?: number | null;
    maxToolOutputTokens?: number | null;
    orderStore?: OrderStore;
    onOrderApproval?: (toolCallId: string, snapshot: OrderApprovalSnapshot) => void;
    approvedOrderUpdates?: ReadonlyMap<string, {
      approvalId: string;
      snapshot: OrderApprovalSnapshot;
    }>;
    approvalTransaction?: PoolClient;
  } = {},
) {
  const {
    userId = null,
    searchDocuments = defaultChatDocumentSearch,
    weatherLookup = fetchCurrentWeather,
    orderStore = getChatTestOverrides()?.orderStore ?? createOrderStore(),
  } = options;
  const executeTool = createAgentToolExecutor((toolName, error) => {
    logStructuredEvent("llm.tool.execution_failed", {
      chatId,
      requestId,
      toolName,
      errorType: error instanceof Error ? error.name : typeof error,
    });
  }, {
    injectFault: getToolFaultInjectorFromEnv(),
    timeoutMsByTool: {
      search_docs: options.documentSearchTimeoutMs === undefined
        ? 15_000
        : options.documentSearchTimeoutMs,
      get_weather: 10_000,
    },
    maxOutputTokens: options.maxToolOutputTokens,
    onEvent(event) {
      logStructuredEvent(`agent.tool.${event.type}`, {
        chatId,
        requestId,
        ...event,
      });
    },
  });

  const completedVersions = new Map<string, { original: number; current: number }>();

  return {
    get_time: tool({
      description: "Get the current system timestamp in ISO 8601 format.",
      inputSchema: timeInputSchema,
      execute: async (_input, { abortSignal, toolCallId }) =>
        executeTool(
          "get_time",
          {},
          () => getCurrentTime(),
          { signal: abortSignal, toolCallId },
        ),
    }),
    calculator: tool({
      description: "Evaluate a basic arithmetic expression.",
      inputSchema: calculatorInputSchema,
      execute: async ({ expression }, { abortSignal, toolCallId }) =>
        executeTool(
          "calculator",
          { expression },
          () => calculate(expression),
          { signal: abortSignal, toolCallId },
        ),
    }),
    search_notes: tool({
      description: "Search the local hardcoded notes dictionary.",
      inputSchema: searchNotesInputSchema,
      execute: async ({ query }, { abortSignal, toolCallId }) =>
        executeTool(
          "search_notes",
          { query },
          () => searchNotes(query),
          { signal: abortSignal, toolCallId },
        ),
    }),
    search_docs: tool({
      description:
        "Search the signed-in user's uploaded documents and return source IDs for citations. Do not treat retrieval failure as evidence that the documents lack the answer.",
      inputSchema: options.documentSearchMaxResults === 5
        ? searchDocsInputSchema.extend({
            top_k: z.number().int().min(1).max(5).default(5),
          })
        : searchDocsInputSchema,
      execute: async ({ query, top_k }, { abortSignal, toolCallId }) =>
        executeTool(
          "search_docs",
          { query, top_k },
          async ({ signal }) => {
            if (!userId) {
              return {
                ok: false as const,
                code: "authentication-required",
                retryable: false,
                error: "Sign in to search uploaded documents.",
              };
            }

            try {
              return await searchDocs(
                {
                  userId,
                  query,
                  topK: top_k,
                  requestId: requestId ?? randomUUID(),
                  chatId,
                  signal,
                },
                searchDocuments,
              );
            } catch (error) {
              logStructuredEvent("agent.tool.search_docs_failed", {
                chatId,
                requestId,
                errorType: error instanceof Error ? error.name : typeof error,
              });
              throw new Error("Document search failed. Please try again.", {
                cause: error,
              });
            }
          },
          { signal: abortSignal, maxRetries: 0, toolCallId },
        ),
    }),
    get_weather: tool({
      description: "Get current weather for a city using OpenWeather.",
      inputSchema: weatherInputSchema,
      execute: async ({ location, units }, { abortSignal, toolCallId }) => {
        const result = await executeTool(
          "get_weather",
          { location, units },
          async ({ signal }) => {
            const weather = await weatherLookup({
              location,
              units,
              signal,
            });
            logStructuredEvent(
              weather.ok ? "tool.weather.completed" : "tool.weather.failed",
              {
                chatId,
                ...(weather.ok
                  ? { location: weather.location }
                  : { errorCode: weather.code }),
              },
            );
            return weather;
          },
          { signal: abortSignal, toolCallId },
        );
        return result;
      },
    }),
    get_recent_usage: tool({
      description:
        "Summarize recent token usage and response latency for this chat from the app's local runtime logs.",
      inputSchema: usageInputSchema,
      execute: async ({ limit }, { abortSignal, toolCallId }) =>
        executeTool("get_recent_usage", { limit }, async () => {
          if (process.env.NODE_ENV !== "development") {
            return {
              ok: false as const,
              error:
                "Usage history is only available in development because no persistent usage database is configured.",
            };
          }

          const requests = getRuntimeLogs()
            .filter(
              (entry) =>
                entry.event === "llm.request.metrics" &&
                entry.chatId === chatId,
            )
            .slice(0, limit)
            .map((entry) => ({
              timestamp: entry.requestedAt,
              status: entry.status,
              estimatedInputTokens: entry.estimatedInputTokens,
              inputTokens: entry.inputTokens,
              outputTokens: entry.outputTokens,
              totalRunTokens: entry.totalRunTokens,
              maxRunTokens: entry.maxRunTokens,
              tokenBudgetExceeded: entry.tokenBudgetExceeded,
              latencyMs: entry.latencyMs,
            }));

          return {
            ok: true as const,
            scope: "current chat",
            requestCount: requests.length,
            requests,
            storage: "development in-memory runtime logs",
          };
        }, { signal: abortSignal, toolCallId }),
    }),
    search_refund_policy: tool({
      description: "Search the demo refund policy before making a refund decision.",
      inputSchema: refundPolicyInputSchema,
      execute: async ({ query }, { abortSignal, toolCallId }) =>
        executeTool(
          "search_refund_policy",
          { query },
          () => searchRefundPolicy(query),
          { signal: abortSignal, toolCallId },
        ),
    }),
    get_order_details: tool({
      description: "Fetch details for a demo order.",
      inputSchema: orderInputSchema,
      execute: async ({ orderId }, { abortSignal, toolCallId }) =>
        executeTool(
          "get_order_details",
          { orderId },
          () => getOrderDetails(orderId, orderStore, options.approvalTransaction),
          { signal: abortSignal, toolCallId },
        ),
    }),
    get_record: tool({
      description:
        "Read one demo order record.",
      inputSchema: recordInputSchema,
      execute: async ({ record_id }, { abortSignal, toolCallId }) =>
        executeTool(
          "get_record",
          { record_id },
          () => getRecord(record_id, orderStore, options.approvalTransaction),
          { signal: abortSignal, toolCallId },
        ),
    }),
    list_records: tool({
      description:
        "List demo order records, optionally filtered by status.",
      inputSchema: listRecordsInputSchema,
      execute: async ({ status }, { abortSignal, toolCallId }) =>
        executeTool(
          "list_records",
          { status },
          () => listRecords(status, orderStore, options.approvalTransaction),
          { signal: abortSignal, toolCallId },
        ),
    }),
    update_record: tool({
      description:
        "Update allowlisted fields on a demo order. A real change requires explicit human approval; an identical patch returns a no-op result without approval or a write.",
      inputSchema: updateRecordInputSchema,
      needsApproval: async ({ record_id, patch }, { toolCallId }) => {
        const result = await withOrderDatabase(() => orderStore.checkUpdate(record_id, patch));
        if (result.ok && "approvalRequired" in result) {
          options.onOrderApproval?.(toolCallId, {
            orderId: record_id,
            version: result.version,
            expiresAt: result.expiresAt,
          });
          return requiresChatToolApproval("update_record");
        }
        return false;
      },
      execute: async ({ record_id, patch }, { abortSignal, toolCallId }) => {
        const approved = options.approvedOrderUpdates?.get(toolCallId);
        if (approved) {
          if (!options.approvalTransaction || approved.snapshot.orderId !== record_id) {
            return { ok: false as const, error: "This update requires a new approval.", code: "approval-required" };
          }
          const prior = completedVersions.get(record_id);
          const expectedVersion = prior?.original === approved.snapshot.version
            ? prior.current
            : approved.snapshot.version;
          logStructuredEvent("agent.tool.started", {
            chatId, requestId, toolName: "update_record", attempt: 1,
          });
          const result = await orderStore.executeApprovedUpdate({
            chatId,
            approvalId: approved.approvalId,
            orderId: record_id,
            expectedVersion,
            expiresAt: approved.snapshot.expiresAt,
            patch,
          }, options.approvalTransaction);
          logStructuredEvent(result.ok ? "agent.tool.completed" : "agent.tool.failed", {
            chatId, requestId, toolName: "update_record", attempt: 1,
            ...(!result.ok ? { code: result.code } : {}),
          });
          if (result.ok) {
            completedVersions.set(record_id, {
              original: approved.snapshot.version,
              current: result.record.version,
            });
          }
          return result;
        }
        return executeTool(
          "update_record",
          { record_id, patch },
          async () => {
            const result = await withOrderDatabase(() => orderStore.checkUpdate(record_id, patch));
            if (!result.ok && result.code === "not-found") {
              return { ok: false as const, error: result.error };
            }
            return result.ok && "approvalRequired" in result
              ? { ok: false as const, error: "This update requires an approval.", code: "approval-required" }
              : result;
          },
          { signal: abortSignal, maxRetries: 0, toolCallId },
        );
      },
    }),
    refund_order: tool({
      description:
        "Simulate a refund for an eligible demo order. This action always requires human approval and never issues a real payment.",
      inputSchema: refundInputSchema,
      needsApproval: requiresChatToolApproval("refund_order"),
      execute: async ({ orderId, amount }, { abortSignal, toolCallId }) =>
        executeTool(
          "refund_order",
          { orderId, amount },
          () => simulateRefund(orderId, amount, orderStore, options.approvalTransaction),
          { signal: abortSignal, maxRetries: 0, toolCallId },
        ),
    }),
    report_tool_error: tool({
      description:
        "Return a bounded tool-call correction to the model. This tool performs no external action.",
      inputSchema: toolCallErrorInputSchema,
      execute: async ({ message, exhausted }, { abortSignal, toolCallId }) =>
        executeTool(
          "report_tool_error",
          { message, exhausted },
          () => ({
            ok: false as const,
            error: exhausted
              ? `${message} The correction limit was reached; explain the issue to the user and stop.`
              : message,
            code: "invalid-tool-call",
            retryable: false,
          }),
          { signal: abortSignal, maxRetries: 0, toolCallId },
        ),
    }),
  };
}

export function getRequiredMixedDocumentWeatherToolChoice(stepNumber: number) {
  if (stepNumber === 0) {
    return { type: "tool" as const, toolName: "search_docs" as const };
  }
  if (stepNumber === 1) {
    return { type: "tool" as const, toolName: "get_weather" as const };
  }
  return undefined;
}

export function buildMixedDocumentWeatherInstructions() {
  return "This request has two independent tasks. First, call search_docs using only the document-related sub-question; do not include the weather request in the document search. Then call get_weather for the location requested by the user. Both calls are required, in that order. In the final answer, answer both parts separately. Cite document-supported claims using only exact [source_id] values returned by search_docs. Use only get_weather output for weather claims. If one tool fails or returns no results, report that part honestly and still provide the other successful result. Never infer weather from the document or say the document must cover weather.";
}

export function buildMixedDocumentWeatherTaskMessage(
  documentQuestion: string,
  weatherLocation: string,
) {
  return `Task details for the combined request: document question ${JSON.stringify(documentQuestion)}; weather location ${JSON.stringify(weatherLocation)}.`;
}

export function validateChatToolInput(toolName: string, input: unknown) {
  if (!Object.hasOwn(CHAT_TOOL_INPUT_SCHEMAS, toolName)) {
    throw new Error(`Unknown tool "${toolName}".`);
  }

  const schema =
    CHAT_TOOL_INPUT_SCHEMAS[
      toolName as keyof typeof CHAT_TOOL_INPUT_SCHEMAS
    ];
  return schema.parse(input);
}

export function getRequiredInitialToolChoice(
  question: string,
  isToolIntent: boolean,
  stepNumber: number,
) {
  const normalized = question.trim();
  const isAdviceQuestion =
    /^(?:how|what|when|where|why|should|can i|could i)\b/i.test(normalized);
  const asksForSupportedChange =
    /\b(?:update|change|modify|set)\b/i.test(normalized) &&
    (DEMO_ORDER_STATUSES.some((status) =>
      new RegExp(`\\b${status}\\b`, "i").test(normalized),
    ) || /\bopened\b|\bunopened\b/i.test(normalized));

  if (
    !isToolIntent ||
    stepNumber !== 0 ||
    isAdviceQuestion ||
    !asksForSupportedChange
  ) {
    return undefined;
  }

  return { type: "tool" as const, toolName: "update_record" as const };
}

export async function getMissingDemoOrderUpdateId(
  question: string,
  isToolIntent: boolean,
  orderStore: OrderStore = getChatTestOverrides()?.orderStore ?? createOrderStore(),
) {
  if (!getRequiredInitialToolChoice(question, isToolIntent, 0)) return null;

  const match =
    /\b(?:demo\s+)?orders?\s+(?:id\s*)?#?([a-z0-9_-]*\d[a-z0-9_-]*)\b/i.exec(
      question,
    );
  const recordId = match?.[1];
  return recordId && !(await getRecord(recordId, orderStore)).ok ? recordId : null;
}
