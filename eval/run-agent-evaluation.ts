import assert from "node:assert/strict";
import { mock } from "node:test";
import { isStepCount, streamText, type UIMessage } from "ai";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { agentTasks, type AgentTask } from "./agent-tasks";
import { runChatRoute } from "./agent-route-harness";
import { getRecord, updateRecord, installOrderFixture, snapshot } from "../tests/support/order-fixture";
import { DEFAULT_TOOL_MAX_RETRIES } from "../lib/agent-tool-executor";
import { resolveApprovalResume } from "../lib/chat-approval-resume";
import { prepareSessionTransition } from "../lib/chat-session-store";
import { MAX_TOOL_REPAIR_ATTEMPTS, MAX_TOOL_STEPS } from "../lib/chat-tool-config";
import {
  createChatTools,
  getRequiredInitialToolChoice,
  validateChatToolInput,
  type ChatDocumentSearch,
} from "../lib/chat-tools";
import {
  classifyQuestionIntent,
  getMixedDocumentWeatherQuestion,
  shouldRetrieveDocuments,
} from "../lib/rag/experimental";
import { DOCUMENT_NOT_COVERED_ANSWER } from "../lib/rag/answer";
import type { WeatherResult } from "../lib/weather";
import type { PoolClient } from "pg";
import type { OrderApprovalSnapshot } from "../lib/order-store";

type TraceEvent = {
  event: string;
  tool?: string;
  input?: unknown;
  output?: unknown;
  [key: string]: unknown;
};
type TaskResult = {
  id: AgentTask["id"];
  scenario: string;
  status: "PASS" | "FAIL" | "BLOCKED";
  details: string;
  trace: TraceEvent[];
};
type ToolCall = { tool: string; input: Record<string, unknown> };
type ChatTools = ReturnType<typeof createChatTools>;

const CHAT_ID = "00000000-0000-4000-8000-000000000001";
const WEATHER: WeatherResult = {
  ok: true,
  location: "Pune, IN",
  temperature: 31.4,
  temperatureUnit: "C",
  description: "clear sky",
  humidityPercent: 42,
  windSpeed: 2.5,
  windSpeedUnit: "m/s",
};
const CLOSURE_CHUNK = {
  chunk_id: "closure-page-17",
  document_id: "mock-js-document",
  source_file: "js-intro.pdf",
  page_number: 17,
  section_title: "Closures",
  content: "The closure reads foo after its value changes to world, so it prints world.",
  token_count: 18,
  similarity: 0.9,
};
const usage = {
  inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 5, text: 5, reasoning: 0 },
};

function toolCallStep(call: ToolCall, index: number) {
  return {
    stream: simulateReadableStream({
      chunks: [
        { type: "stream-start" as const, warnings: [] },
        {
          type: "tool-call" as const,
          toolCallId: `call-${index}`,
          toolName: call.tool,
          input: JSON.stringify(call.input),
        },
        {
          type: "finish" as const,
          usage,
          finishReason: { unified: "tool-calls" as const, raw: "tool_calls" },
        },
      ],
    }),
  };
}

function textStep(text: string) {
  return {
    stream: simulateReadableStream({
      chunks: [
        { type: "stream-start" as const, warnings: [] },
        { type: "text-start" as const, id: "final" },
        { type: "text-delta" as const, id: "final", delta: text },
        { type: "text-end" as const, id: "final" },
        {
          type: "finish" as const,
          usage,
          finishReason: { unified: "stop" as const, raw: "stop" },
        },
      ],
    }),
  };
}

function object(value: unknown): Record<string, unknown> {
  assert.ok(value && typeof value === "object" && !Array.isArray(value));
  return value as Record<string, unknown>;
}

function outputFor(trace: TraceEvent[], tool: string) {
  const event = trace.find((item) => item.event === "tool_result" && item.tool === tool);
  assert.ok(event, `Missing ${tool} result.`);
  return object(event.output);
}

function addRouteToolTrace(events: Array<Record<string, unknown>>, trace: TraceEvent[]) {
  const calls = new Map<unknown, string>();
  for (const event of events) {
    if (event.type === "tool-input-available" && typeof event.toolName === "string") {
      calls.set(event.toolCallId, event.toolName);
      trace.push({ event: "tool_call", tool: event.toolName, input: event.input, toolCallId: event.toolCallId });
    } else if (event.type === "tool-output-available") {
      trace.push({ event: "tool_result", tool: calls.get(event.toolCallId), output: event.output, toolCallId: event.toolCallId });
    }
  }
}

function makeTools(options: {
  searchDocuments?: ChatDocumentSearch;
  weatherLookup?: NonNullable<Parameters<typeof createChatTools>[2]>["weatherLookup"];
  approvedOrderUpdates?: Map<string, { approvalId: string; snapshot: OrderApprovalSnapshot }>;
  approvalTransaction?: PoolClient;
} = {}) {
  return createChatTools(CHAT_ID, "agent-evaluation", {
    userId: "evaluation-user",
    approvedOrderUpdates: options.approvedOrderUpdates,
    approvalTransaction: options.approvalTransaction,
    searchDocuments: options.searchDocuments ?? (async () => ({ chunks: [] })),
    weatherLookup: options.weatherLookup ?? (async ({ location, units }) => {
      assert.equal(location, "Pune");
      assert.equal(units, "metric");
      return WEATHER;
    }),
  });
}

async function runScript(input: {
  question: string;
  calls: ToolCall[];
  tools: ChatTools;
  trace: TraceEvent[];
  answer?: (trace: TraceEvent[]) => string;
}) {
  let step = 0;
  const model = new MockLanguageModelV4({
    doStream: async () => {
      const call = input.calls[step];
      step += 1;
      if (call) return toolCallStep(call, step);
      assert.ok(input.answer, "Unexpected model request after approval.");
      return textStep(input.answer(input.trace));
    },
  });
  const stream = streamText({
    model,
    messages: [{ role: "user", content: input.question }],
    tools: input.tools,
    stopWhen: isStepCount(MAX_TOOL_STEPS),
    prepareStep: ({ stepNumber }) => {
      const choice = getRequiredInitialToolChoice(
        input.question,
        classifyQuestionIntent(input.question).intent === "tool",
        stepNumber,
      );
      return choice ? { toolChoice: choice } : undefined;
    },
    onChunk({ chunk }) {
      if (chunk.type === "tool-call") {
        input.trace.push({
          event: "tool_call",
          tool: chunk.toolName,
          input: chunk.input,
          toolCallId: chunk.toolCallId,
        });
      } else if (chunk.type === "tool-error") {
        input.trace.push({
          event: "tool_error",
          tool: chunk.toolName,
          toolCallId: chunk.toolCallId,
        });
      }
    },
    onStepFinish({ toolResults }) {
      for (const result of toolResults) {
        input.trace.push({
          event: "tool_result",
          tool: result.toolName,
          output: result.output,
          toolCallId: result.toolCallId,
        });
      }
    },
  });
  const answer = await stream.text;
  const steps = await stream.steps;
  const content = await stream.content;
  for (const part of content) {
    if (part.type === "tool-approval-request") {
      input.trace.push({
        event: "approval_request",
        tool: part.toolCall.toolName,
        input: part.toolCall.input,
        approvalId: part.approvalId,
      });
    }
  }
  if (answer) input.trace.push({ event: "answer", output: answer });
  return { answer, steps, content, model };
}

function toolRouteBlock(question: string) {
  const intent = classifyQuestionIntent(question).intent;
  if (shouldRetrieveDocuments(intent) && !getMixedDocumentWeatherQuestion(question)) {
    return `Production classifies this as ${intent} and normally routes it to direct RAG, not the tool-enabled path.`;
  }
  return undefined;
}

async function evaluateApproval(task: AgentTask, trace: TraceEvent[], approved: boolean) {
  const original = getRecord("123");
  assert.ok(original.ok, "Demo record 123 is missing.");
  const saved = structuredClone(original.record);
  try {
    assert.ok(updateRecord("123", { opened: true }).ok);
    const before = getRecord("123");
    assert.ok(before.ok);
    const approvedOrderUpdates = new Map<string, { approvalId: string; snapshot: OrderApprovalSnapshot }>();
    const tools = makeTools({ approvedOrderUpdates, approvalTransaction: {} as PoolClient });
    const originalExecute = tools.update_record.execute;
    assert.ok(originalExecute);
    let executions = 0;
    const tracedTools: ChatTools = {
      ...tools,
      update_record: {
        ...tools.update_record,
        execute: (args, options) => {
          executions += 1;
          trace.push({ event: "approved_execution", tool: "update_record", input: args });
          return originalExecute(args, options);
        },
      },
    };
    const result = await runScript({
      question: task.input,
      calls: [{ tool: "update_record", input: { record_id: "123", patch: { opened: false } } }],
      tools: tracedTools,
      trace,
    });
    const request = result.content.find((part) => part.type === "tool-approval-request");
    assert.ok(request && request.type === "tool-approval-request", "Expected an approval request.");
    approvedOrderUpdates.set(request.toolCall.toolCallId, {
      approvalId: request.approvalId,
      snapshot: snapshot(),
    });
    assert.equal(request.toolCall.toolName, "update_record");
    const validatedInput = validateChatToolInput("update_record", request.toolCall.input);
    const part: UIMessage["parts"][number] = {
      type: "tool-update_record",
      toolCallId: request.toolCall.toolCallId,
      state: "approval-requested",
      input: validatedInput,
      approval: { id: request.approvalId },
    };
    assert.deepEqual(getRecord("123"), before);
    assert.equal(executions, 0);
    trace.push({ event: "record_before_decision", output: before.record });
    const transition = prepareSessionTransition(
      {
        messages: [{ id: "assistant", role: "assistant", parts: [part] }],
        pendingToolCalls: [{
          approvalId: request.approvalId,
          toolCallId: request.toolCall.toolCallId,
          toolName: "update_record",
          input: validatedInput,
          orderSnapshot: snapshot(),
        }],
        status: "awaiting_approval",
        stepCount: 1,
        runTokenCount: 0,
      },
      { type: "approval", approvalResponses: [{ id: request.approvalId, approved }] },
      validateChatToolInput,
    );
    const resolved = await resolveApprovalResume({
      messages: transition.messages,
      tools: tracedTools,
      modelMessages: [{ role: "user", content: task.input }],
      requestId: "agent-evaluation",
      chatId: CHAT_ID,
    });
    const after = getRecord("123");
    assert.ok(after.ok);
    trace.push({ event: "approval_decision", approved, output: resolved.calls });
    if (resolved.calls[0]?.outcome === "available") {
      trace.push({ event: "tool_result", tool: "update_record", output: resolved.calls[0].output });
    }
    trace.push({ event: "record_after_decision", output: after.record });
    trace.push({ event: "approval_answer", output: resolved.answer });
    assert.equal(executions, approved ? 1 : 0);
    assert.deepEqual(after.record, { ...before.record, opened: !approved });
    if (approved) {
      assert.equal(resolved.calls[0]?.outcome, "available");
      assert.ok(object(object(resolved.calls[0]).output).changed);
    } else {
      assert.equal(resolved.calls[0]?.outcome, "denied");
      assert.match(resolved.answer, /rejected/i);
    }
    return toolRouteBlock(task.input);
  } finally {
    const restored = updateRecord("123", { status: saved.status, opened: saved.opened });
    assert.ok(restored.ok, "Could not restore the evaluation fixture.");
    assert.deepEqual(getRecord("123"), original);
    trace.push({ event: "record_restored", output: saved });
  }
}

async function evaluateTask(task: AgentTask, trace: TraceEvent[]): Promise<string | undefined> {
  const callWeather = { tool: "get_weather", input: { location: "Pune", units: "metric" } };
  switch (task.id) {
    case "A1": {
      const model = new MockLanguageModelV4({
        doStream: [textStep("The sky appears blue because the atmosphere scatters shorter blue wavelengths of sunlight more strongly.")],
      });
      const result = await runChatRoute({
        question: task.input,
        model,
      });
      trace.push(...result.events.map((event) => ({ event: "route_event", output: event })));
      const answer = result.events.filter((event) => event.type === "text-delta").map((event) => String(event.delta)).join("");
      assert.equal(result.retrievals.length, 0);
      assert.equal(result.events.some((event) => event.type === "tool-input-available"), false);
      assert.equal(result.events.some((event) => event.type === "data-document-citations"), false);
      assert.match(answer, /scatter/i);
      assert.doesNotMatch(answer, /\[[^\]]+\]/);
      return undefined;
    }
    case "A2": {
      const result = await runScript({
        question: task.input,
        calls: [callWeather],
        tools: makeTools(),
        trace,
        answer: (events) => {
          const weather = outputFor(events, "get_weather");
          return `${weather.location}: ${weather.temperature} ${weather.temperatureUnit}, ${weather.description}.`;
        },
      });
      assert.deepEqual(outputFor(trace, "get_weather"), WEATHER);
      assert.match(result.answer, /31\.4 C, clear sky/);
      assert.match(JSON.stringify(result.model.doStreamCalls.at(-1)), /clear sky/);
      return toolRouteBlock(task.input);
    }
    case "A3": {
      let modelStep = 0;
      const model = new MockLanguageModelV4({
        doStream: async (options) => {
          modelStep += 1;
          if (modelStep === 1) {
            return textStep(JSON.stringify({ needs_split: false, sub_queries: [task.input] }));
          }
          assert.equal(modelStep, 2);
          const match = JSON.stringify(options.prompt).match(/so it prints (\w+)\./);
          assert.ok(match, "The answer model did not receive the search result.");
          return textStep(`The closure prints ${match[1]} [1].`);
        },
      });
      const result = await runChatRoute({
        question: task.input,
        model,
        chunks: [{ ...CLOSURE_CHUNK, hybrid_score: 0.03, vector_rank: 1, keyword_rank: 1 }],
      });
      trace.push(...result.events.map((event) => ({ event: "route_event", output: event })));
      trace.push({ event: "retrievals", output: result.retrievals });
      assert.equal(result.documentToolResults.length, 1);
      const toolResult = result.documentToolResults[0];
      trace.push({ event: "tool_call", tool: toolResult.tool, input: toolResult.input });
      trace.push({ event: "tool_result", tool: toolResult.tool, output: toolResult.output });
      assert.deepEqual(toolResult.input, { query: task.input, top_k: 5 });
      assert.ok(result.logs.some((entry) => entry.event === "agent.tool.started" && entry.toolName === "search_docs"));
      assert.ok(result.logs.some((entry) => entry.event === "agent.tool.completed" && entry.toolName === "search_docs"));
      const output = object(toolResult.output);
      assert.equal(output.ok, true);
      assert.ok(Array.isArray(output.results));
      assert.equal(output.results.length, 1);
      assert.equal(output.results[0].content, CLOSURE_CHUNK.content);
      assert.equal(output.results[0].page_number, 17);
      assert.equal(output.results[0].source_id, CLOSURE_CHUNK.chunk_id);
      const answer = result.events.filter((event) => event.type === "text-delta").map((event) => String(event.delta)).join("");
      const sources = result.events.find((event) => event.type === "data-document-citations")?.data;
      assert.equal(result.retrievals.length, 1);
      assert.equal(result.retrievals[0].query, task.input);
      assert.equal(result.retrievals[0].userId, "evaluation-user");
      assert.match(answer, /world \[1\]/);
      assert.ok(Array.isArray(sources));
      assert.deepEqual(sources.map((source) => [source.id, source.sourceFile, source.pageNumber]), [[1, "js-intro.pdf", 17]]);
      assert.equal(sources[0].chunkId, output.results[0].chunk_id);
      assert.ok(JSON.stringify(model.doStreamCalls.at(-1)).includes(output.results[0].content));
      trace.push({ event: "citations", output: sources });
      return undefined;
    }
    case "A4": {
      mock.timers.enable({ apis: ["Date"], now: new Date("2025-01-02T03:04:05.000Z") });
      try {
        const result = await runScript({
          question: task.input,
          calls: [callWeather, { tool: "get_time", input: {} }],
          tools: makeTools(),
          trace,
          answer: (events) => {
            const weather = outputFor(events, "get_weather");
            const time = outputFor(events, "get_time");
            return `${weather.location}: ${weather.temperature} ${weather.temperatureUnit}, ${weather.description}. Time: ${time.timestamp}.`;
          },
        });
        assert.deepEqual(outputFor(trace, "get_weather"), WEATHER);
        const time = outputFor(trace, "get_time");
        assert.equal(time.timestamp, "2025-01-02T03:04:05.000Z");
        assert.ok(result.answer.includes(String(time.timestamp)));
        assert.match(result.answer, /31\.4 C, clear sky/);
        assert.match(JSON.stringify(result.model.doStreamCalls.at(-1)), /clear sky/);
        assert.ok(JSON.stringify(result.model.doStreamCalls.at(-1)).includes(String(time.timestamp)));
        return toolRouteBlock(task.input);
      } finally {
        mock.timers.reset();
      }
    }
    case "A5": {
      const model = new MockLanguageModelV4({
        doStream: [
          toolCallStep({ tool: "get_record", input: { record_id: "123" } }, 1),
          toolCallStep({ tool: "calculator", input: { expression: "5000 / 1000" } }, 2),
          textStep("5000 INR is 5 thousand."),
        ],
      });
      const result = await runChatRoute({ question: task.input, model });
      addRouteToolTrace(result.events, trace);
      const answer = result.events.filter((event) => event.type === "text-delta").map((event) => String(event.delta)).join("");
      trace.push({ event: "answer", output: answer });
      assert.deepEqual(
        trace.filter((event) => event.event === "tool_call" || event.event === "tool_result")
          .map((event) => `${event.event}:${event.tool}`),
        ["tool_call:get_record", "tool_result:get_record", "tool_call:calculator", "tool_result:calculator"],
      );
      assert.equal(object(outputFor(trace, "get_record").record).amount, 5000);
      assert.equal(object(outputFor(trace, "get_record").record).recordId, "123");
      assert.equal(object(outputFor(trace, "get_record").record).currency, "INR");
      assert.deepEqual(trace.find((event) => event.event === "tool_call" && event.tool === "get_record")?.input, { record_id: "123" });
      assert.deepEqual(trace.find((event) => event.event === "tool_call" && event.tool === "calculator")?.input, { expression: "5000 / 1000" });
      assert.equal(outputFor(trace, "calculator").result, 5);
      assert.match(answer, /5000 INR is 5 thousand/);
      assert.match(JSON.stringify(model.doStreamCalls[1]), /5000/);
      assert.ok(JSON.stringify(model.doStreamCalls[2]).includes("5000 / 1000"));
      assert.equal(result.retrievals.length, 0);
      return undefined;
    }
    case "A6": {
      assert.throws(() => validateChatToolInput("calculator", { expression: 42 }));
      let executions = 0;
      const tools = makeTools();
      const execute = tools.calculator.execute;
      assert.ok(execute);
      const tracedTools: ChatTools = {
        ...tools,
        calculator: {
          ...tools.calculator,
          execute: (args, options) => {
            executions += 1;
            return execute(args, options);
          },
        },
      };
      await runScript({
        question: task.input,
        calls: [{ tool: "calculator", input: { expression: 42 } }],
        tools: tracedTools,
        trace,
        answer: () => "The calculator input is invalid; the expression must be a string.",
      });
      assert.equal(executions, 0);
      assert.ok(trace.some((event) => event.event === "tool_error" && event.tool === "calculator"));
      const model = new MockLanguageModelV4({
        doStream: [
          textStep(JSON.stringify({ needs_split: false, sub_queries: [task.input] })),
          toolCallStep({ tool: "calculator", input: { expression: 42 } }, 1),
          toolCallStep({ tool: "calculator", input: { expression: 42 } }, 2),
          textStep("Unexpected extra model step."),
        ],
      });
      const result = await runChatRoute({ question: task.input, model, generalMode: true });
      addRouteToolTrace(result.events, trace);
      const repairs = result.logs.filter((entry) => entry.event === "agent.tool_call.repaired");
      trace.push({ event: "repairs", output: repairs });
      trace.push({ event: "executor_starts", output: result.logs.filter((entry) => entry.event === "agent.tool.started") });
      const answer = result.events.filter((event) => event.type === "text-delta").map((event) => String(event.delta)).join("");
      trace.push({ event: "answer", output: answer });
      assert.equal(repairs.length, MAX_TOOL_REPAIR_ATTEMPTS);
      assert.equal(result.logs.some((entry) => entry.event === "agent.tool.started" && entry.toolName === "calculator"), false);
      assert.equal(model.doStreamCalls.length, MAX_TOOL_REPAIR_ATTEMPTS + 1);
      const correctionCalls = trace.filter((event) => event.event === "tool_call" && event.tool === "report_tool_error");
      assert.equal(correctionCalls.length, MAX_TOOL_REPAIR_ATTEMPTS);
      assert.equal(object(correctionCalls.at(-1)?.input).exhausted, true);
      assert.doesNotMatch(answer, /\bat .+:\d+:\d+/);
      assert.match(answer, /valid tool call|invalid|correction/i);
      return undefined;
    }
    case "A7": {
      let attempts = 0;
      const result = await runScript({
        question: task.input,
        calls: [callWeather],
        tools: makeTools({
          weatherLookup: async ({ location, units }) => {
            assert.equal(location, "Pune");
            assert.equal(units, "metric");
            attempts += 1;
            trace.push({ event: "weather_attempt", attempt: attempts });
            return { ok: false, code: "timeout", error: "Weather service timed out.", retryable: true };
          },
        }),
        trace,
        answer: (events) => `Weather unavailable: ${outputFor(events, "get_weather").error}`,
      });
      assert.equal(attempts, DEFAULT_TOOL_MAX_RETRIES + 1);
      assert.equal(outputFor(trace, "get_weather").code, "timeout");
      assert.match(result.answer, /unavailable.*timed out/i);
      assert.doesNotMatch(result.answer, /31\.4|clear sky|\bat .+:\d+:\d+/);
      assert.match(JSON.stringify(result.model.doStreamCalls.at(-1)), /timed out/);
      return toolRouteBlock(task.input);
    }
    case "A8":
      return evaluateApproval(task, trace, true);
    case "A9":
      return evaluateApproval(task, trace, false);
    case "A10": {
      const model = new MockLanguageModelV4({
        doStream: async () => { throw new Error("Abstention must not call the model."); },
      });
      const result = await runChatRoute({
        question: task.input,
        model,
        chunks: [{ ...CLOSURE_CHUNK, similarity: 0.1, hybrid_score: 0.03, vector_rank: 1, keyword_rank: 1 }],
      });
      trace.push(...result.events.map((event) => ({ event: "route_event", output: event })));
      trace.push({ event: "retrievals", output: result.retrievals });
      assert.equal(result.retrievals.length, 1);
      assert.equal(result.retrievals[0].userId, "evaluation-user");
      assert.equal(result.retrievals[0].query, task.input);
      assert.equal(model.doStreamCalls.length, 0);
      const answer = result.events.filter((event) => event.type === "text-delta").map((event) => String(event.delta)).join("");
      assert.equal(answer, DOCUMENT_NOT_COVERED_ANSWER);
      assert.equal(result.events.some((event) => event.type === "data-document-citations"), false);
      trace.push({ event: "abstention", output: answer });
      return undefined;
    }
  }
}

async function main() {
  installOrderFixture();
  const savedFetch = globalThis.fetch;
  const savedInfo = console.info;
  const savedFaultMode = process.env.AGENT_FAULT_MODE;
  const savedFaultRate = process.env.AGENT_FAULT_RATE;
  const environment: Record<string, string | undefined> = process.env;
  const savedNodeEnv = environment.NODE_ENV;
  const results: TaskResult[] = [];
  try {
    globalThis.fetch = async () => { throw new Error("Network access is disabled during agent evaluation."); };
    console.info = () => {};
    delete process.env.AGENT_FAULT_MODE;
    delete process.env.AGENT_FAULT_RATE;
    environment.NODE_ENV = "test";
    for (const task of agentTasks) {
      const trace: TraceEvent[] = [];
      try {
        const blocked = await evaluateTask(task, trace);
        results.push({
          id: task.id,
          scenario: task.scenario,
          status: blocked ? "BLOCKED" : "PASS",
          details: blocked ?? (["A1", "A3", "A5", "A6", "A10"].includes(task.id)
            ? "Chat route checks passed with simulated model and fixtures."
            : "Simulated SDK/tool component checks passed."),
          trace,
        });
      } catch (error) {
        results.push({
          id: task.id,
          scenario: task.scenario,
          status: "FAIL",
          details: error instanceof Error ? error.message : String(error),
          trace,
        });
      }
    }
  } finally {
    globalThis.fetch = savedFetch;
    console.info = savedInfo;
    if (savedFaultMode === undefined) delete process.env.AGENT_FAULT_MODE;
    else process.env.AGENT_FAULT_MODE = savedFaultMode;
    if (savedFaultRate === undefined) delete process.env.AGENT_FAULT_RATE;
    else process.env.AGENT_FAULT_RATE = savedFaultRate;
    if (savedNodeEnv === undefined) delete environment.NODE_ENV;
    else environment.NODE_ENV = savedNodeEnv;
  }
  const passed = results.filter((result) => result.status === "PASS").length;
  const blocked = results.filter((result) => result.status === "BLOCKED").length;
  const failed = results.filter((result) => result.status === "FAIL").length;
  const score = passed / agentTasks.length * 100;
  if (process.argv.includes("--json")) {
    console.log(JSON.stringify({ results, passed, blocked, failed, score }, null, 2));
  } else {
    console.log("Simulated model and providers; results do not measure live model behavior.");
    console.log("ID | Scenario | Status | Details");
    for (const result of results) {
      console.log(`${result.id} | ${result.scenario} | ${result.status} | ${result.details}`);
      if (process.argv.includes("--trace")) console.log(`  trace: ${JSON.stringify(result.trace)}`);
    }
    console.log(`Score: ${passed}/${agentTasks.length} (${score}%). Blocked: ${blocked}. Failed: ${failed}.`);
  }
  if (failed > 0) process.exitCode = 1;
}

main().catch((error: unknown) => {
  console.error("Agent evaluation failed:", error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
});
