import {
  Annotation,
  Command,
  END,
  interrupt,
  isGraphInterrupt,
  MemorySaver,
  START,
  StateGraph,
} from "@langchain/langgraph";
import {
  type JSONValue,
  type ModelMessage,
  type ToolExecutionOptions,
  type ToolSet,
} from "ai";
import {
  CHAT_TOOL_INSTRUCTIONS,
  CHAT_TOOL_SCHEMAS,
  createChatTools,
  validateChatToolInput,
} from "@/lib/chat-tools";
import { requiresChatToolApproval } from "@/lib/chat-tool-risk";
import { logStructuredEvent, streamLlm } from "@/lib/llm";
import { SYSTEM_PROMPTS } from "@/lib/prompts";
import {
  DEFAULT_GROQ_INPUT_TOKEN_BUDGET,
  selectRecentContextWithinBudget,
} from "@/lib/token-preflight";

type ToolCall = {
  toolCallId: string;
  toolName: string;
  input: unknown;
};

type ApprovalRequest = {
  approvalId: string;
  toolName: string;
  arguments: unknown;
};

type ApprovalDecision = {
  approved: boolean;
  input?: unknown;
};

type AgentStatus = "running" | "completed" | "limit_reached";

type ModelStepResult = {
  text: string;
  toolCalls: ToolCall[];
};

type ModelStep = (input: {
  messages: ModelMessage[];
  system: string;
  step: number;
  signal?: AbortSignal;
}) => Promise<ModelStepResult>;

type RunnableChatTool = {
  description?: string;
  inputSchema: unknown;
  execute?: (
    input: unknown,
    options: ToolExecutionOptions<object>,
  ) => unknown | Promise<unknown>;
  needsApproval?: boolean | ((input: unknown) => boolean);
};

type AgentState = {
  messages: ModelMessage[];
  pendingToolCalls: ToolCall[];
  llmSteps: number;
  toolCallsProcessed: number;
  status: AgentStatus;
};

const State = Annotation.Root({
  messages: Annotation<ModelMessage[]>({
    reducer: (_current, update) => update,
    default: () => [],
  }),
  pendingToolCalls: Annotation<ToolCall[]>({
    reducer: (_current, update) => update,
    default: () => [],
  }),
  llmSteps: Annotation<number>({
    reducer: (_current, update) => update,
    default: () => 0,
  }),
  toolCallsProcessed: Annotation<number>({
    reducer: (_current, update) => update,
    default: () => 0,
  }),
  status: Annotation<AgentStatus>({
    reducer: (_current, update) => update,
    default: () => "running",
  }),
});

function getToolDefinitions(tools: ToolSet) {
  return new Map(
    Object.entries(tools).map(([name, definition]) => [
      name,
      definition as unknown as RunnableChatTool,
    ]),
  );
}

function makeToolResultMessage(
  call: ToolCall,
  output: unknown,
): ModelMessage {
  return {
    role: "tool",
    content: [
      {
        type: "tool-result",
        toolCallId: call.toolCallId,
        toolName: call.toolName,
        output: { type: "json", value: toJSONValue(output) },
      },
    ],
  };
}

function toJSONValue(value: unknown): JSONValue {
  const serialized = JSON.stringify(value);
  if (serialized === undefined) {
    throw new Error("Tool call arguments must be JSON serializable.");
  }
  return JSON.parse(serialized) as JSONValue;
}

function isApprovalRequired(
  toolName: string,
  tool: RunnableChatTool,
  input: unknown,
) {
  if (requiresChatToolApproval(toolName)) return true;
  if (typeof tool.needsApproval === "function") {
    return tool.needsApproval(input);
  }
  return tool.needsApproval === true;
}

function makeAssistantMessage(
  text: string,
  toolCalls: ToolCall[],
): ModelMessage {
  const content: Extract<ModelMessage, { role: "assistant" }>["content"] = [];
  if (text) content.push({ type: "text", text });
  for (const call of toolCalls) {
    content.push({
      type: "tool-call",
      toolCallId: call.toolCallId,
      toolName: call.toolName,
      input: toJSONValue(call.input),
    });
  }
  return { role: "assistant", content };
}

async function runProviderStep(input: {
  messages: ModelMessage[];
  system: string;
  step: number;
  requestId: string;
  chatId: string;
  tools: ToolSet;
  signal?: AbortSignal;
  onTextDelta?: (delta: string) => void;
}): Promise<ModelStepResult> {
  const modelTools = Object.fromEntries(
    Object.entries(input.tools).map(([name, definition]) => {
      const modelDefinition = { ...definition };
      delete modelDefinition.execute;
      delete modelDefinition.needsApproval;
      return [name, modelDefinition];
    }),
  ) as ToolSet;

  const selection = selectRecentContextWithinBudget({
    messages: input.messages,
    systemPrompt: input.system,
    toolSchemas: CHAT_TOOL_SCHEMAS,
    maxInputTokens: DEFAULT_GROQ_INPUT_TOKEN_BUDGET,
  });
  if (!selection.messages || !selection.estimate) {
    throw new Error("The agent context exceeds the configured input-token budget.");
  }

  const result = streamLlm({
    requestId: input.requestId,
    chatId: input.chatId,
    estimatedInputTokens: selection.estimate.estimatedInputTokens,
    system: input.system,
    messages: selection.messages,
    tools: modelTools,
    abortSignal: input.signal,
    stopWhen: [({ steps }) => steps.length >= 1],
    onChunk({ chunk }) {
      if (chunk.type === "text-delta") input.onTextDelta?.(chunk.text);
    },
  });
  if (!("steps" in result)) {
    throw new Error("The model response did not expose completed steps.");
  }
  const finalStep = (await result.steps).at(-1);
  if (!finalStep) {
    throw new Error("The model returned no agent step.");
  }

  logStructuredEvent("agent.langgraph.llm_step", {
    requestId: input.requestId,
    chatId: input.chatId,
    step: input.step,
    toolCallCount: finalStep.toolCalls.length,
    hasText: Boolean(finalStep.text),
  });
  return {
    text: finalStep.text,
    toolCalls: finalStep.toolCalls.map((call) => ({
      toolCallId: call.toolCallId,
      toolName: call.toolName,
      input: call.input,
    })),
  };
}

export function createLangGraphAgent(options: {
  chatId: string;
  requestId: string;
  userId?: string | null;
  system?: string;
  maxLlmSteps?: number;
  maxToolCalls?: number;
  tools?: ToolSet;
  modelStep?: ModelStep;
  onTextDelta?: (delta: string) => void;
}) {
  const {
    chatId,
    requestId,
    userId = null,
    system = `${SYSTEM_PROMPTS.defaultAssistant}\n\n${CHAT_TOOL_INSTRUCTIONS}`,
    maxLlmSteps = 8,
    maxToolCalls = 12,
    tools = createChatTools(chatId, requestId, { userId }),
    modelStep,
    onTextDelta,
  } = options;
  const toolDefinitions = getToolDefinitions(tools);

  const llmNode = async (
    state: AgentState,
    config: { signal?: AbortSignal },
  ) => {
    if (state.llmSteps >= maxLlmSteps) {
      return { status: "limit_reached" as const };
    }

    const result = modelStep
      ? await modelStep({
          messages: state.messages,
          system,
          step: state.llmSteps + 1,
          signal: config.signal,
        })
      : await runProviderStep({
          messages: state.messages,
          system,
          step: state.llmSteps + 1,
          requestId,
          chatId,
          tools,
          signal: config.signal,
          onTextDelta,
        });
    const messages = [
      ...state.messages,
      makeAssistantMessage(result.text, result.toolCalls),
    ];
    logStructuredEvent("agent.langgraph.step_completed", {
      requestId,
      chatId,
      step: state.llmSteps + 1,
      toolCallCount: result.toolCalls.length,
    });
    return {
      messages,
      pendingToolCalls: result.toolCalls,
      llmSteps: state.llmSteps + 1,
      status: result.toolCalls.length === 0 ? "completed" as const : "running" as const,
    };
  };

  const toolNode = async (state: AgentState, config: { signal?: AbortSignal }) => {
    const [call, ...remainingCalls] = state.pendingToolCalls;
    if (!call) return { pendingToolCalls: [], status: "running" as const };

    const tool = toolDefinitions.get(call.toolName);
    let output: unknown;
    if (!tool?.execute) {
      output = {
        ok: false,
        code: "unknown-tool",
        retryable: false,
        error: "The requested tool is not available.",
      };
    } else if (
      state.toolCallsProcessed >= maxToolCalls ||
      state.llmSteps >= maxLlmSteps
    ) {
      output = {
        ok: false,
        code: "agent-limit",
        retryable: false,
        error: "The agent reached its execution limit before this tool could run.",
      };
    } else {
      try {
        let input = validateChatToolInput(call.toolName, call.input);
        if (isApprovalRequired(call.toolName, tool, input)) {
          const decision = interrupt<ApprovalRequest, ApprovalDecision>({
            approvalId: call.toolCallId,
            toolName: call.toolName,
            arguments: input,
          });
          if (!decision.approved) {
            output = {
              ok: false,
              code: "user-declined",
              retryable: false,
              error: "The user declined this action.",
            };
            logStructuredEvent("agent.langgraph.approval_rejected", {
              requestId,
              chatId,
              approvalId: call.toolCallId,
              toolName: call.toolName,
            });
          } else {
            input = validateChatToolInput(
              call.toolName,
              decision.input ?? input,
            );
            logStructuredEvent("agent.langgraph.approval_granted", {
              requestId,
              chatId,
              approvalId: call.toolCallId,
              toolName: call.toolName,
            });
          }
        }

        if (output === undefined) {
          output = await tool.execute(input, {
            toolCallId: call.toolCallId,
            messages: state.messages,
            abortSignal: config.signal,
            context: {},
          });
        }
      } catch (error) {
        if (isGraphInterrupt(error)) throw error;
        output = {
          ok: false,
          code: "tool-execution-failed",
          retryable: false,
          error:
            error instanceof Error && error.name.includes("Zod")
              ? "Tool arguments did not pass validation."
              : "The tool failed; no successful result was confirmed.",
        };
        logStructuredEvent("agent.langgraph.tool_failed", {
          requestId,
          chatId,
          toolName: call.toolName,
          errorType: error instanceof Error ? error.name : typeof error,
        });
      }
    }

    const messages = [...state.messages, makeToolResultMessage(call, output)];
    const processed = state.toolCallsProcessed + 1;
    const limitReached =
      processed >= maxToolCalls || state.llmSteps >= maxLlmSteps;
    logStructuredEvent("agent.langgraph.tool_completed", {
      requestId,
      chatId,
      toolName: call.toolName,
      toolCallId: call.toolCallId,
      successful: !(
        output !== null &&
        typeof output === "object" &&
        "ok" in output &&
        output.ok === false
      ),
    });
    return {
      messages,
      pendingToolCalls: remainingCalls,
      toolCallsProcessed: processed,
      status: limitReached ? "limit_reached" as const : "running" as const,
    };
  };

  const graph = new StateGraph(State)
    .addNode("llm", llmNode)
    .addNode("tools", toolNode)
    .addEdge(START, "llm")
    .addConditionalEdges("llm", (state) =>
      state.pendingToolCalls.length > 0 ? "tools" : "end",
    {
      tools: "tools",
      end: END,
    })
    .addConditionalEdges("tools", (state) => {
      if (state.pendingToolCalls.length > 0) return "tools";
      if (state.llmSteps >= maxLlmSteps || state.toolCallsProcessed >= maxToolCalls) {
        return "end";
      }
      return "llm";
    }, {
      tools: "tools",
      llm: "llm",
      end: END,
    })
    .compile({ checkpointer: new MemorySaver() });

  return {
    async invoke(input: {
      messages: ModelMessage[];
      threadId: string;
      resume?: ApprovalDecision;
      signal?: AbortSignal;
    }) {
      const config = {
        configurable: { thread_id: input.threadId },
        signal: input.signal,
      };
      const graphInput = input.resume
        ? new Command<unknown>({ resume: input.resume })
        : { messages: input.messages };
      const result = await graph.invoke(
        graphInput as Parameters<typeof graph.invoke>[0],
        config,
      );
      const interrupted = (result as typeof result & {
        __interrupt__?: Array<{ value: ApprovalRequest }>;
      }).__interrupt__?.[0]?.value;
      if (interrupted) {
        logStructuredEvent("agent.langgraph.approval_requested", {
          requestId,
          chatId,
          approvalId: interrupted.approvalId,
          toolName: interrupted.toolName,
        });
      }
      return {
        ...result,
        status: interrupted
          ? "waiting_for_approval" as const
          : result.status,
        pendingApproval: interrupted,
      };
    },
  };
}
