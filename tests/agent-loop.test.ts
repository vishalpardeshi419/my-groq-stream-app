
import test from "node:test";
import assert from "node:assert/strict";
import type { ModelMessage } from "ai";

import {
  runAgentLoop,
  type AgentModelResponse,
  type AgentToolCall,
} from "../lib/agent-loop";

// Infer the options type because AgentLoopOptions is not exported.
type AgentLoopOptions = Parameters<typeof runAgentLoop>[2];

const initialMessages: ModelMessage[] = [
  {
    role: "user",
    content: "Help me with this request.",
  },
];

// Build a mock model response.
function modelResponse(
  text: string,
  toolCalls: AgentToolCall[] = [],
): AgentModelResponse {
  const content = [
    ...(text ? [{ type: "text" as const, text }] : []),
    ...toolCalls.map((call) => ({
      type: "tool-call" as const,
      toolCallId: call.toolCallId,
      toolName: call.toolName,
      input: call.input,
    })),
  ];

  return {
    text,
    toolCalls,
    assistantMessage: {
      role: "assistant",
      content,
    } as ModelMessage,
  };
}

// Build a mock tool-result message.
function toolResultMessage(
  call: AgentToolCall,
  result: unknown,
): ModelMessage {
  return {
    role: "tool",
    content: [
      {
        type: "tool-result",
        toolCallId: call.toolCallId,
        toolName: call.toolName,
        output: {
          type: "json",
          value: result,
        },
      },
    ],
  } as ModelMessage;
}

// Common mock dependencies.
// Individual tests can override any callback.
function makeOptions(
  overrides: Partial<AgentLoopOptions> = {},
): AgentLoopOptions {
  return {
    callModel: async () => modelResponse("Default answer"),
    executeTool: async () => ({ ok: true }),
    makeToolResultMessage: (call, result) =>
      toolResultMessage(call, result),
    ...overrides,
  };
}

test("returns a normal answer without calling tools", async () => {
  const result = await runAgentLoop(
    "test-direct",
    initialMessages,
    makeOptions({
      callModel: async () => modelResponse("Hello from the agent"),
    }),
  );

  assert.equal(result.answer, "Hello from the agent");
  assert.equal(result.stopReason, "completed");
});

test("executes one tool and then returns the final answer", async () => {
  let modelCallCount = 0;
  let executedTool = false;

  const weatherCall: AgentToolCall = {
    toolCallId: "call-weather-1",
    toolName: "get_weather",
    input: { city: "Pune" },
  };

  const result = await runAgentLoop(
    "test-one-tool",
    initialMessages,
    makeOptions({
      callModel: async () => {
        modelCallCount += 1;

        if (modelCallCount === 1) {
          return modelResponse("", [weatherCall]);
        }

        return modelResponse("The weather in Pune is sunny.");
      },

      executeTool: async (name, input) => {
        assert.equal(name, "get_weather");
        assert.deepEqual(input, { city: "Pune" });

        executedTool = true;

        return {
          temperature: 28,
          condition: "sunny",
        };
      },
    }),
  );

  assert.equal(executedTool, true);
  assert.equal(modelCallCount, 2);
  assert.equal(
    result.answer,
    "The weather in Pune is sunny.",
  );
  assert.equal(result.stopReason, "completed");
});

test("executes multiple tool calls", async () => {
  let modelCallCount = 0;
  const executedTools: string[] = [];

  const toolCalls: AgentToolCall[] = [
    {
      toolCallId: "call-1",
      toolName: "get_weather",
      input: { city: "Pune" },
    },
    {
      toolCallId: "call-2",
      toolName: "get_time",
      input: { city: "Pune" },
    },
  ];

  const result = await runAgentLoop(
    "test-multiple-tools",
    initialMessages,
    makeOptions({
      callModel: async () => {
        modelCallCount += 1;

        if (modelCallCount === 1) {
          return modelResponse("", toolCalls);
        }

        return modelResponse("Here are the weather and time details.");
      },

      executeTool: async (name) => {
        executedTools.push(name);
        return { ok: true, tool: name };
      },
    }),
  );

  assert.deepEqual(executedTools, [
    "get_weather",
    "get_time",
  ]);

  assert.equal(modelCallCount, 2);
  assert.equal(result.stopReason, "completed");
  assert.equal(
    result.answer,
    "Here are the weather and time details.",
  );
});

test("normalizes a tool execution failure", async () => {
  let modelCallCount = 0;

  const results: unknown[] = [];
  const modelInputs: ModelMessage[][] = [];

  const failingCall: AgentToolCall = {
    toolCallId: "call-failure",
    toolName: "get_weather",
    input: { city: "Pune" },
  };

  const result = await runAgentLoop(
    "test-tool-failure",
    initialMessages,
    makeOptions({
      callModel: async (messages) => {
        modelCallCount += 1;
        modelInputs.push(messages);

        // First call: model requests the weather tool.
        if (modelCallCount === 1) {
          return modelResponse("", [failingCall]);
        }

        // Second call: model receives the tool error
        // and responds without calling the tool again.
        return modelResponse(
          "I couldn't retrieve the weather because the Weather API is unavailable.",
        );
      },

      executeTool: async () => {
        throw new Error("Weather API unavailable");
      },

      makeToolResultMessage: (call, toolResult) => {
        results.push(toolResult);
        return toolResultMessage(call, toolResult);
      },
    }),
  );

  // Tool execution should happen only once.
  assert.equal(results.length, 1);

  // Verify that the execution error was normalized.
  const failure = results[0] as {
    ok: boolean;
    error: {
      message: string;
      retryable: boolean;
    };
  };

  assert.equal(failure.ok, false);
  assert.equal(
    failure.error.message,
    "Weather API unavailable",
  );
  assert.equal(typeof failure.error.retryable, "boolean");

  // The model should receive the tool error in its next call.
  assert.equal(modelCallCount, 2);
  assert.ok(
    JSON.stringify(modelInputs[1]).includes(
      "Weather API unavailable",
    ),
    "The second model call should receive the normalized tool error",
  );

  // The agent should complete with a normal answer.
  assert.equal(
    result.answer,
    "I couldn't retrieve the weather because the Weather API is unavailable.",
  );
  assert.equal(result.stopReason, "completed");
});

test("stops when the model repeats the same tool call", async () => {
  let modelCallCount = 0;
  let toolExecutionCount = 0;

  const repeatedCall: AgentToolCall = {
    toolCallId: "call-repeat",
    toolName: "get_weather",
    input: { city: "Pune" },
  };

  const result = await runAgentLoop(
    "test-repeated-call",
    initialMessages,
    makeOptions({
      callModel: async () => {
        modelCallCount += 1;
        return modelResponse("", [repeatedCall]);
      },

      executeTool: async () => {
        toolExecutionCount += 1;
        return { temperature: 28 };
      },
    }),
  );

  assert.equal(result.stopReason, "repeated-call");
  assert.equal(toolExecutionCount, 1);
  assert.equal(modelCallCount, 2);
});

test("stops when the maximum number of steps is reached", async () => {
  let modelCallCount = 0;

  const toolCall: AgentToolCall = {
    toolCallId: "call-max-steps",
    toolName: "get_weather",
    input: { city: "Pune" },
  };

  const result = await runAgentLoop(
    "test-max-steps",
    initialMessages,
    makeOptions({
      maxSteps: 1,

      callModel: async () => {
        modelCallCount += 1;
        return modelResponse("", [toolCall]);
      },

      executeTool: async () => ({ temperature: 28 }),
    }),
  );

  assert.equal(result.stopReason, "max-steps");
  assert.equal(modelCallCount, 1);
});

test("stops when the model call times out", async () => {
  const result = await runAgentLoop(
    "test-timeout",
    initialMessages,
    makeOptions({
      timeoutMs: 20,

      callModel: async (_messages, signal) =>
        new Promise<AgentModelResponse>((_resolve, reject) => {
          const rejectOnAbort = () => {
            reject(signal.reason);
          };

          if (signal.aborted) {
            rejectOnAbort();
            return;
          }

          signal.addEventListener("abort", rejectOnAbort, {
            once: true,
          });
        }),
    }),
  );

  assert.equal(result.stopReason, "timeout");
});
