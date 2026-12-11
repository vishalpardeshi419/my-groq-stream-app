import assert from "node:assert/strict";
import test from "node:test";
import { isStepCount, streamText, tool } from "ai";
import type { ModelMessage } from "ai";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { countTokens } from "gpt-tokenizer/model/gpt-oss-120b";
import { z } from "zod";
import {
  isRunTokenBudgetExceeded,
  MAX_RUN_TOKENS,
  MAX_TOOL_STEPS,
} from "../lib/chat-tool-config";
import {
  compactToolResultHistory,
  DEFAULT_GROQ_INPUT_TOKEN_BUDGET,
  estimateInputTokens,
  isWithinInputTokenBudget,
  selectRecentContextWithinBudget,
  TOKEN_PREFLIGHT_SAFETY_MARGIN,
} from "../lib/token-preflight";

const systemPrompt = "Be helpful. Use tools only when useful.";
const toolSchemas = [
  {
    name: "get_weather",
    inputSchema: { type: "object", properties: { location: { type: "string" } } },
  },
];

test("preflight counts system/message text, tool schemas, and safety reserve", () => {
  const estimate = estimateInputTokens({
    systemPrompt,
    toolSchemas,
    messages: [{ role: "user", content: "Weather in Pune?" }],
  });

  assert.ok(estimate);
  assert.ok(estimate.messageTokens > 0);
  assert.ok(estimate.toolSchemaTokens > 0);
  assert.equal(estimate.safetyMarginTokens, TOKEN_PREFLIGHT_SAFETY_MARGIN);
  assert.equal(
    estimate.estimatedInputTokens,
    estimate.messageTokens +
      estimate.toolSchemaTokens +
      TOKEN_PREFLIGHT_SAFETY_MARGIN,
  );
});

test("preflight counts assistant reasoning and tool call/result history", () => {
  const messages: ModelMessage[] = [
    {
      role: "assistant",
      content: [
        { type: "reasoning", text: "Call weather for Pune." },
        {
          type: "tool-call",
          toolCallId: "call-1",
          toolName: "get_weather",
          input: { location: "Pune, IN" },
        },
      ],
    },
    {
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: "call-1",
          toolName: "get_weather",
          output: { type: "json", value: { ok: true, temperature: 31 } },
        },
      ],
    },
  ];

  const estimate = estimateInputTokens({ messages, systemPrompt, toolSchemas });
  assert.ok(estimate);
  assert.ok(estimate.messageTokens > 0);
});

test("old tool results are compacted while the most recent messages are preserved", () => {
  const messages: ModelMessage[] = [
    { role: "user", content: "First request." },
    { role: "assistant", content: "Looking it up." },
    {
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: "old-call",
          toolName: "search_notes",
          output: {
            type: "json",
            value: { content: "large note ".repeat(1_000) },
          },
        },
      ],
    },
    { role: "assistant", content: "Older answer." },
    { role: "user", content: "Second request." },
    { role: "assistant", content: "Checking again." },
    {
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: "recent-call",
          toolName: "search_notes",
          output: { type: "json", value: { content: "recent note" } },
        },
      ],
    },
    { role: "assistant", content: "Recent answer." },
  ];

  const result = compactToolResultHistory(messages, 64);
  const olderOutput = result.messages[2];
  const recentOutput = result.messages[6];

  assert.equal(result.compactedCount, 1);
  assert.deepEqual(messages[2], {
    role: "tool",
    content: [
      {
        type: "tool-result",
        toolCallId: "old-call",
        toolName: "search_notes",
        output: {
          type: "json",
          value: { content: "large note ".repeat(1_000) },
        },
      },
    ],
  });
  assert.ok(olderOutput.role === "tool");
  assert.ok(olderOutput.content[0].type === "tool-result");
  assert.ok(
    "value" in olderOutput.content[0].output &&
      typeof olderOutput.content[0].output.value === "object" &&
      olderOutput.content[0].output.value !== null &&
      "toolOutputTruncated" in olderOutput.content[0].output.value,
  );
  if (
    olderOutput.content[0].type === "tool-result" &&
    "value" in olderOutput.content[0].output &&
    typeof olderOutput.content[0].output.value === "object" &&
    olderOutput.content[0].output.value !== null
  ) {
    assert.ok(countTokens(JSON.stringify(olderOutput.content[0].output.value)) <= 64);
  }
  assert.deepEqual(recentOutput, messages[6]);
});

test("preflight rejects unsupported image content instead of undercounting", () => {
  const messages: ModelMessage[] = [
    {
      role: "user",
      content: [
        { type: "image", image: new Uint8Array([1, 2, 3]), mediaType: "image/png" },
      ],
    },
  ];

  assert.equal(
    estimateInputTokens({ messages, systemPrompt, toolSchemas }),
    null,
  );
});

test("input budget includes exactly-at-limit requests and rejects overflow", () => {
  const estimate = estimateInputTokens({
    messages: [{ role: "user", content: "A boundary test." }],
    systemPrompt,
    toolSchemas,
  });

  assert.ok(estimate);
  assert.equal(
    isWithinInputTokenBudget(estimate.estimatedInputTokens, estimate.estimatedInputTokens),
    true,
  );
  assert.equal(
    isWithinInputTokenBudget(estimate.estimatedInputTokens, estimate.estimatedInputTokens - 1),
    false,
  );
});

test("recent-context selection drops old complete turns when they exceed budget", () => {
  const latestMessage: ModelMessage = {
    role: "user",
    content: "Latest question?",
  };
  const messages: ModelMessage[] = [
    { role: "user", content: "Old question ".repeat(300) },
    { role: "assistant", content: "Old answer ".repeat(300) },
    { role: "user", content: "Recent question?" },
    { role: "assistant", content: "Recent answer." },
    latestMessage,
  ];
  const latestEstimate = estimateInputTokens({
    messages: [latestMessage],
    systemPrompt,
    toolSchemas,
  });
  assert.ok(latestEstimate);

  const selected = selectRecentContextWithinBudget({
    messages,
    systemPrompt,
    toolSchemas,
    maxInputTokens: latestEstimate.estimatedInputTokens,
  });

  assert.ok(selected.messages);
  assert.ok(selected.droppedMessageCount >= 2);
  assert.deepEqual(selected.messages[0], latestMessage);
  assert.equal(selected.estimate?.estimatedInputTokens, latestEstimate.estimatedInputTokens);
});

test("subsequent-step budgeting preserves complete tool-call and tool-result pairs", () => {
  const recentMessages: ModelMessage[] = [
    { role: "user", content: "What is the weather in Pune?" },
    {
      role: "assistant",
      content: [
        {
          type: "tool-call",
          toolCallId: "weather-call",
          toolName: "get_weather",
          input: { location: "Pune" },
        },
      ],
    },
    {
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: "weather-call",
          toolName: "get_weather",
          output: {
            type: "json",
            value: { ok: true, location: "Pune, IN", temperature: 26.75 },
          },
        },
      ],
    },
  ];
  const recentEstimate = estimateInputTokens({
    messages: recentMessages,
    systemPrompt,
    toolSchemas,
  });
  assert.ok(recentEstimate);

  const selected = selectRecentContextWithinBudget({
    messages: [
      { role: "user", content: "An older question. ".repeat(1_000) },
      { role: "assistant", content: "An older answer. ".repeat(1_000) },
      ...recentMessages,
    ],
    systemPrompt,
    toolSchemas,
    maxInputTokens: recentEstimate.estimatedInputTokens,
  });

  assert.ok(selected.messages);
  assert.equal(selected.droppedMessageCount, 2);
  const toolCall = selected.messages.find(
    (message) =>
      message.role === "assistant" &&
      Array.isArray(message.content) &&
      message.content.some(
        (part) => part.type === "tool-call" && part.toolCallId === "weather-call",
      ),
  );
  const toolResult = selected.messages.find(
    (message) =>
      message.role === "tool" &&
      Array.isArray(message.content) &&
      message.content.some(
        (part) => part.type === "tool-result" && part.toolCallId === "weather-call",
      ),
  );
  assert.ok(toolCall);
  assert.ok(toolResult);
});

test("AI SDK prepareStep budgets the continuation after a tool result", async () => {
  const usage = {
    inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 },
    outputTokens: { total: 5, text: 5, reasoning: 0 },
  };
  const model = new MockLanguageModelV4({
    doStream: [
      {
        stream: simulateReadableStream({
          chunks: [
            { type: "stream-start", warnings: [] },
            {
              type: "tool-call",
              toolCallId: "weather-call",
              toolName: "get_weather",
              input: JSON.stringify({ location: "Pune" }),
            },
            {
              type: "finish",
              usage,
              finishReason: { unified: "tool-calls", raw: "tool_calls" },
            },
          ],
        }),
      },
      {
        stream: simulateReadableStream({
          chunks: [
            { type: "stream-start", warnings: [] },
            { type: "text-start", id: "answer" },
            { type: "text-delta", id: "answer", delta: "26.75 C" },
            { type: "text-end", id: "answer" },
            {
              type: "finish",
              usage,
              finishReason: { unified: "stop", raw: "stop" },
            },
          ],
        }),
      },
    ],
  });
  const preparedSteps: number[] = [];
  let continuationIncludedToolResult = false;
  const result = streamText({
    model,
    system: systemPrompt,
    messages: [{ role: "user", content: "What is the weather in Pune?" }],
    tools: {
      get_weather: tool({
        inputSchema: z.object({ location: z.string() }),
        execute: async () => ({
          ok: true,
          location: "Pune, IN",
          temperature: 26.75,
        }),
      }),
    },
    stopWhen: isStepCount(2),
    prepareStep: ({ messages, stepNumber }) => {
      preparedSteps.push(stepNumber);
      const selected = selectRecentContextWithinBudget({
        messages,
        systemPrompt,
        toolSchemas,
        maxInputTokens: DEFAULT_GROQ_INPUT_TOKEN_BUDGET,
      });
      assert.ok(selected.messages);
      if (stepNumber === 1) {
        continuationIncludedToolResult = selected.messages.some(
          (message) =>
            message.role === "tool" &&
            Array.isArray(message.content) &&
            message.content.some(
              (part) =>
                part.type === "tool-result" &&
                part.toolCallId === "weather-call",
            ),
        );
      }
      return { messages: selected.messages };
    },
  });

  assert.equal(await result.text, "26.75 C");
  assert.deepEqual(preparedSteps, [0, 1]);
  assert.equal(continuationIncludedToolResult, true);
  assert.equal(model.doStreamCalls.length, 2);
});

test("Groq-sized context selection drops older turns and preserves the latest question", () => {
  const latestQuestion: ModelMessage = {
    role: "user",
    content: "what is weather in pune",
  };
  const messages: ModelMessage[] = [
    { role: "user", content: "Old question. ".repeat(4_000) },
    { role: "assistant", content: "Old answer. ".repeat(4_000) },
    latestQuestion,
  ];

  const selected = selectRecentContextWithinBudget({
    messages,
    systemPrompt,
    toolSchemas,
    maxInputTokens: DEFAULT_GROQ_INPUT_TOKEN_BUDGET,
  });

  assert.ok(selected.messages);
  assert.ok(selected.droppedMessageCount > 0);
  assert.deepEqual(selected.messages.at(-1), latestQuestion);
  assert.ok(
    selected.estimate &&
      selected.estimate.estimatedInputTokens <= DEFAULT_GROQ_INPUT_TOKEN_BUDGET,
  );
});

test("the shared stop condition allows at most eight model/tool steps", async () => {
  const stopWhen = isStepCount(MAX_TOOL_STEPS);
  const steps = (length: number) => Array.from({ length }, () => ({})) as never[];

  assert.equal(await stopWhen({ steps: steps(MAX_TOOL_STEPS - 1) }), false);
  assert.equal(await stopWhen({ steps: steps(MAX_TOOL_STEPS) }), true);
});

test("the run token budget includes input and output tokens across steps", () => {
  assert.equal(
    isRunTokenBudgetExceeded({
      steps: [
        { usage: { inputTokens: MAX_RUN_TOKENS - 20, outputTokens: 10 } },
        { usage: { inputTokens: 5, outputTokens: 5 } },
      ],
    }),
    true,
  );
  assert.equal(
    isRunTokenBudgetExceeded({
      steps: [{ usage: { inputTokens: MAX_RUN_TOKENS - 1, outputTokens: 0 } }],
    }),
    false,
  );
  assert.equal(
    isRunTokenBudgetExceeded({
      steps: [{ usage: { inputTokens: 100, outputTokens: 100 } }],
      previousTokens: MAX_RUN_TOKENS - 150,
    }),
    true,
  );
});
