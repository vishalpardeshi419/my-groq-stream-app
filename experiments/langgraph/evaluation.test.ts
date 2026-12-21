import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import test from "node:test";
import { tool, type ModelMessage, type ToolExecutionOptions, type ToolSet } from "ai";
import {
  CHAT_TOOL_INPUT_SCHEMAS,
  createChatTools,
  validateChatToolInput,
} from "@/lib/chat-tools";
import { requiresChatToolApproval } from "@/lib/chat-tool-risk";
import { createLangGraphAgent } from "./agent";

type PlannedCall = {
  toolCallId: string;
  toolName: string;
  input: unknown;
};

type Scenario = {
  name: string;
  calls: PlannedCall[];
  approval?: { approved: boolean; input?: unknown };
  failingWeather?: boolean;
};

const scenarios: Scenario[] = [
  {
    name: "document retrieval returns citation source IDs",
    calls: [{ toolCallId: "docs-1", toolName: "search_docs", input: { query: "policy", top_k: 2 } }],
  },
  {
    name: "database record query",
    calls: [{ toolCallId: "record-1", toolName: "get_record", input: { record_id: "123" } }],
  },
  {
    name: "mocked weather API call",
    calls: [{ toolCallId: "weather-1", toolName: "get_weather", input: { location: "Pune, IN" } }],
  },
  {
    name: "multiple tool calls in sequence",
    calls: [
      { toolCallId: "time-1", toolName: "get_time", input: {} },
      { toolCallId: "calc-1", toolName: "calculator", input: { expression: "2 + 2" } },
    ],
  },
  {
    name: "invalid tool arguments",
    calls: [{ toolCallId: "invalid-1", toolName: "calculator", input: { expression: 4 } }],
  },
  {
    name: "tool execution failure",
    calls: [{ toolCallId: "weather-fail", toolName: "get_weather", input: { location: "Pune, IN" } }],
    failingWeather: true,
  },
  {
    name: "approved risky update",
    calls: [{ toolCallId: "update-approved", toolName: "update_record", input: { record_id: "123", patch: { opened: false } } }],
    approval: { approved: true },
  },
  {
    name: "rejected risky update",
    calls: [{ toolCallId: "update-rejected", toolName: "update_record", input: { record_id: "123", patch: { opened: false } } }],
    approval: { approved: false },
  },
  {
    name: "edited arguments are revalidated before execution",
    calls: [{ toolCallId: "update-edited", toolName: "update_record", input: { record_id: "123", patch: { opened: false } } }],
    approval: { approved: true, input: { record_id: "123", patch: { status: "shipped" } } },
  },
  {
    name: "approval pause resumes without repeating the action",
    calls: [
      { toolCallId: "record-before-approval", toolName: "get_record", input: { record_id: "123" } },
      { toolCallId: "update-resume", toolName: "update_record", input: { record_id: "123", patch: { opened: false } } },
    ],
    approval: { approved: true },
  },
];

type EvaluationTool = {
  needsApproval?: boolean;
  execute?: (
    input: unknown,
    options: ToolExecutionOptions<object>,
  ) => unknown | Promise<unknown>;
};

function createScenarioTools(
  scenario: Scenario,
  executionCount: { updates: number; records: number },
): ToolSet {
  const defaults = createChatTools(
    `day19-${randomUUID()}`,
    `day19-${randomUUID()}`,
    {
      userId: "day19-evaluation-user",
      searchDocuments: async () => ({
        chunks: [
          {
            chunk_id: "source-1",
            document_id: "document-1",
            source_file: "policy.txt",
            page_number: 1,
            section_title: null,
            content: "Demo policy excerpt.",
            similarity: 0.9,
            token_count: 4,
          },
        ],
      }),
    },
  );
  return Object.assign(defaults, {
    get_record: tool({
      description: "Read the test record fixture.",
      inputSchema: CHAT_TOOL_INPUT_SCHEMAS.get_record,
      execute: async ({ record_id }) => {
        executionCount.records += 1;
        return { ok: true, record_id };
      },
    }),
    search_docs: tool({
      description: "Search the test document fixture.",
      inputSchema: CHAT_TOOL_INPUT_SCHEMAS.search_docs,
      execute: async () => ({
        ok: true,
        results: [{ source_id: "source-1", content: "Demo policy excerpt." }],
      }),
    }),
    get_weather: tool({
      description: "Read the test weather fixture.",
      inputSchema: CHAT_TOOL_INPUT_SCHEMAS.get_weather,
      execute: async () => {
        if (scenario.failingWeather) throw new Error("mock weather outage");
        return { ok: true, location: "Pune, IN", temperature: 26.75, temperatureUnit: "C" };
      },
    }),
    update_record: tool({
      description: "Update the test record after approval.",
      inputSchema: CHAT_TOOL_INPUT_SCHEMAS.update_record,
      needsApproval: true,
      execute: async (input) => {
        executionCount.updates += 1;
        return { ok: true, ...input };
      },
    }),
  });
}

function isApprovalRequired(name: string, toolDefinition: EvaluationTool) {
  return requiresChatToolApproval(name) || toolDefinition.needsApproval === true;
}

async function runExistingToolDefinitions(
  scenario: Scenario,
  executionCount: { updates: number; records: number },
) {
  const tools = createScenarioTools(scenario, executionCount) as Record<
    string,
    EvaluationTool
  >;
  const results: unknown[] = [];

  for (const call of scenario.calls) {
    const definition = tools[call.toolName];
    assert.ok(definition?.execute, `missing tool ${call.toolName}`);
    let input: unknown;
    try {
      input = validateChatToolInput(call.toolName, call.input);
    } catch {
      results.push({
        ok: false,
        code: "invalid-tool-call",
        error: "Tool arguments did not pass validation.",
      });
      continue;
    }

    if (isApprovalRequired(call.toolName, definition)) {
      if (!scenario.approval) return { status: "waiting_for_approval", results };
      if (!scenario.approval.approved) {
        results.push({ ok: false, code: "user-declined" });
        continue;
      }
    }

    const finalInput =
      scenario.approval?.approved && scenario.approval.input
        ? validateChatToolInput(call.toolName, scenario.approval.input)
        : input;
    try {
      results.push(
        await definition.execute(finalInput, {
          toolCallId: call.toolCallId,
          messages: [],
          abortSignal: undefined,
          context: {},
        }),
      );
    } catch {
      results.push({
        ok: false,
        code: "tool-execution-failed",
        retryable: false,
        error: "The tool failed; no successful result was confirmed.",
      });
    }
  }
  return { status: "completed", results };
}

async function runLangGraphScenario(
  scenario: Scenario,
  executionCount: { updates: number; records: number },
) {
  let modelStep = 0;
  const threadId = randomUUID();
  const tools = createScenarioTools(scenario, executionCount);
  const agent = createLangGraphAgent({
    chatId: "day19-evaluation",
    requestId: randomUUID(),
    tools,
    modelStep: async () => {
      modelStep += 1;
      return modelStep === 1
        ? { text: "", toolCalls: scenario.calls }
        : { text: "Scenario completed.", toolCalls: [] };
    },
  });
  let result = await agent.invoke({
    messages: [{ role: "user", content: scenario.name }],
    threadId,
  });
  if (result.status === "waiting_for_approval") {
    assert.ok(scenario.approval, "approval result was not specified");
    result = await agent.invoke({
      messages: [],
      threadId,
      resume: scenario.approval,
    });
  }
  return result;
}

test("Day 18 scenario matrix: existing tool definitions and LangGraph", async (t) => {
  for (const scenario of scenarios) {
    await t.test(scenario.name, async () => {
      const baselineExecutions = { updates: 0, records: 0 };
      const graphExecutions = { updates: 0, records: 0 };
      const baseline = await runExistingToolDefinitions(
        scenario,
        baselineExecutions,
      );
      const graph = await runLangGraphScenario(scenario, graphExecutions);

      assert.equal(baseline.status, "completed");
      assert.equal(graph.status, "completed");
      assert.equal(baseline.results.length, scenario.calls.length);
      assert.equal(graph.messages.filter((message: ModelMessage) => message.role === "tool").length, scenario.calls.length);

      if (scenario.approval?.approved) {
        assert.equal(baselineExecutions.updates, 1);
        assert.equal(graphExecutions.updates, 1);
      } else if (scenario.approval?.approved === false) {
        assert.equal(baselineExecutions.updates, 0);
        assert.equal(graphExecutions.updates, 0);
      }
      if (scenario.name.includes("without repeating")) {
        assert.equal(baselineExecutions.records, 1);
        assert.equal(graphExecutions.records, 1);
      }
      if (scenario.failingWeather) {
        assert.deepEqual(baseline.results[0], {
          ok: false,
          code: "tool-execution-failed",
          retryable: false,
          error: "The tool failed; no successful result was confirmed.",
        });
      }
    });
  }
});
