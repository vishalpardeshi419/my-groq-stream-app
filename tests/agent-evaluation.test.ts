import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import test from "node:test";
import { MockLanguageModelV4, simulateReadableStream } from "ai/test";
import { agentTasks } from "../eval/agent-tasks";
import { runChatRoute } from "../eval/agent-route-harness";
import { getChatTestOverrides, withChatTestOverrides } from "../lib/chat-test-context";

type Event = {
  event: string;
  tool?: string;
  input?: unknown;
  output?: unknown;
};
type Result = {
  id: string;
  status: "PASS" | "FAIL" | "BLOCKED";
  trace: Event[];
};

function answerStep(text: string) {
  return {
    stream: simulateReadableStream({ chunks: [
      { type: "stream-start" as const, warnings: [] },
      { type: "text-start" as const, id: "answer" },
      { type: "text-delta" as const, id: "answer", delta: text },
      { type: "text-end" as const, id: "answer" },
      { type: "finish" as const, usage: {
        inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 },
        outputTokens: { total: 5, text: 5, reasoning: 0 },
      }, finishReason: { unified: "stop" as const, raw: "stop" } },
    ] }),
  };
}

const closureChunk = {
  chunk_id: "closure",
  document_id: "document",
  source_file: "js-intro.pdf",
  page_number: 17,
  section_title: null,
  content: "The closure prints world.",
  token_count: 5,
  similarity: 0.9,
  hybrid_score: 0.03,
  vector_rank: 1,
  keyword_rank: 1,
};

test("a citation following punctuation does not trigger a retry", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
    const model = new MockLanguageModelV4({
      doStream: [answerStep("The closure prints world.\u202f[1]")],
    });
    const result = await runChatRoute({
      question: "What does the document say about closures?",
      model,
      chunks: [closureChunk],
    });
    assert.equal(model.doStreamCalls.length, 1);
    assert.equal(result.logs.some((entry) => entry.event === "chat.rag.answer.citation_retry"), false);
    const citations = result.events.find((event) => event.type === "data-document-citations")?.data;
    assert.ok(Array.isArray(citations));
    assert.equal(citations[0].pageNumber, 17);
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("a failed citation retry does not verify an answer with an uncited claim", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
    const model = new MockLanguageModelV4({
      doStream: [
        answerStep("The closure prints world [1]. An unsupported claim."),
        answerStep("The closure prints world without a citation."),
      ],
    });
    const result = await runChatRoute({
      question: "What does the document say about closures?",
      model,
      chunks: [closureChunk],
    });
    assert.equal(model.doStreamCalls.length, 2);
    assert.ok(result.logs.some((entry) => entry.event === "chat.rag.answer.citation_retry_failed"));
    assert.ok(result.logs.some((entry) =>
      entry.event === "chat.rag.answer.citation_retry" &&
      entry.reason === "document-answer-had-uncited-statements"));
    assert.equal(result.events.some((event) => event.type === "data-document-citations"), false);
    const source = result.events.find((event) => event.type === "data-answer-source")?.data;
    assert.ok(source && typeof source === "object" && "mode" in source);
    assert.equal(source.mode, "unverified");
    const answer = result.events.filter((event) => event.type === "text-delta").map((event) => event.delta).join("");
    assert.ok(answer.startsWith("The closure prints world [1]. An unsupported claim."));
    assert.match(answer, /citation verification failed/i);
    assert.match(answer, /may not be fully supported by the document/i);
    assert.doesNotMatch(answer, /service is busy/i);
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("a successful citation retry returns the verified answer", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
    const model = new MockLanguageModelV4({
      doStream: [
        answerStep("The closure prints world [1]. An unsupported claim."),
        answerStep("The closure prints world [1]."),
      ],
    });
    const result = await runChatRoute({
      question: "What does the document say about closures?",
      model,
      chunks: [closureChunk],
    });
    assert.equal(model.doStreamCalls.length, 2);
    assert.equal(result.logs.some((entry) => entry.event === "chat.rag.answer.citation_retry_failed"), false);
    const answer = result.events.filter((event) => event.type === "text-delta").map((event) => event.delta).join("");
    assert.equal(answer, "The closure prints world [1].");
    const citations = result.events.find((event) => event.type === "data-document-citations")?.data;
    assert.ok(Array.isArray(citations));
    assert.equal(citations[0].pageNumber, 17);
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("chat test overrides are test-only and isolated across concurrent calls", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  try {
    env.NODE_ENV = "production";
    assert.throws(() => withChatTestOverrides({}, () => {}), /only available in the test environment/);
    assert.equal(getChatTestOverrides(), undefined);
    env.NODE_ENV = "test";
    const first = {};
    const second = {};
    await Promise.all([
      withChatTestOverrides(first, async () => {
        await new Promise((resolve) => setTimeout(resolve, 5));
        assert.equal(getChatTestOverrides(), first);
      }),
      withChatTestOverrides(second, async () => {
        await Promise.resolve();
        assert.equal(getChatTestOverrides(), second);
      }),
    ]);
    assert.equal(getChatTestOverrides(), undefined);
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("document tool preserves five large chunks and cites the actual fifth result", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
    const chunks = Array.from({ length: 5 }, (_, index) => ({
      chunk_id: `chunk-${index + 1}`,
      document_id: "document",
      source_file: "javascript.pdf",
      page_number: index + 1,
      section_title: "Closures",
      content: index === 4 ? "The closure prints world." : "context ".repeat(700),
      token_count: 700,
      similarity: 0.9,
      hybrid_score: 0.05 - index * 0.001,
      vector_rank: index + 1,
      keyword_rank: index + 1,
    }));
    const model = new MockLanguageModelV4({
      doStream: [{
        stream: simulateReadableStream({ chunks: [
          { type: "stream-start", warnings: [] },
          { type: "text-start", id: "answer" },
          { type: "text-delta", id: "answer", delta: "The closure prints world [5]." },
          { type: "text-end", id: "answer" },
          { type: "finish", usage: {
            inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 },
            outputTokens: { total: 5, text: 5, reasoning: 0 },
          }, finishReason: { unified: "stop", raw: "stop" } },
        ] }),
      }],
    });
    const result = await runChatRoute({
      question: "What does the document say about closures?",
      model,
      chunks,
    });
    assert.equal(result.retrievals[0].topK, 5);
    const output = result.documentToolResults[0].output;
    assert.ok(output && typeof output === "object" && "results" in output);
    assert.ok(Array.isArray(output.results));
    assert.equal(output.results.length, 5);
    assert.equal(output.results[4].content, chunks[4].content);
    assert.match(JSON.stringify(model.doStreamCalls.at(-1)), /The closure prints world/);
    const citations = result.events.find((event) => event.type === "data-document-citations")?.data;
    assert.ok(Array.isArray(citations));
    assert.deepEqual(citations.map(({ id, chunkId, pageNumber }) => [id, chunkId, pageNumber]), [[5, "chunk-5", 5]]);
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("document tool failure returns a service error without generating an answer", async () => {
  const env: Record<string, string | undefined> = process.env;
  const original = env.NODE_ENV;
  env.NODE_ENV = "test";
  try {
    const model = new MockLanguageModelV4({
      doStream: async () => { throw new Error("The answer model must not be called."); },
    });
    const result = await runChatRoute({
      question: "What does the document say about closures?",
      model,
      retrievalError: new Error("private retrieval error"),
      expectedStatus: 503,
    });
    assert.match(result.body, /Unable to retrieve your documents/);
    assert.doesNotMatch(result.body, /private retrieval error/);
    assert.equal(model.doStreamCalls.length, 0);
    assert.ok(result.logs.some((entry) => entry.event === "agent.tool.failed" && entry.toolName === "search_docs"));
  } finally {
    if (original === undefined) delete env.NODE_ENV;
    else env.NODE_ENV = original;
  }
});

test("agent evaluation reports honest scores and traces isolated approvals and retries", () => {
  const child = spawnSync(
    process.execPath,
    ["--import", "tsx", "eval/run-agent-evaluation.ts", "--json"],
    {
      encoding: "utf8",
      timeout: 20_000,
      env: { ...process.env, AGENT_FAULT_MODE: "http-500", AGENT_FAULT_RATE: "1" },
    },
  );
  assert.ifError(child.error);
  assert.equal(child.status, 0, child.stderr);
  const report: {
    results: Result[];
    passed: number;
    blocked: number;
    failed: number;
    score: number;
  } = JSON.parse(child.stdout);
  assert.deepEqual(report.results.map(({ id }) => id), agentTasks.map(({ id }) => id));
  assert.equal(report.failed, 0);
  assert.equal(report.passed, report.results.filter(({ status }) => status === "PASS").length);
  assert.equal(report.blocked, report.results.filter(({ status }) => status === "BLOCKED").length);
  assert.equal(report.score, report.passed / 10 * 100);
  for (const id of ["A1", "A3", "A5", "A6", "A10"]) {
    assert.equal(report.results.find((result) => result.id === id)?.status, "PASS", id);
  }
  const documentTrace = report.results.find(({ id }) => id === "A3")?.trace;
  assert.deepEqual(documentTrace?.filter(({ event }) => event === "tool_call" || event === "tool_result")
    .map(({ event, tool }) => `${event}:${tool}`), ["tool_call:search_docs", "tool_result:search_docs"]);
  assert.deepEqual(documentTrace?.find(({ event }) => event === "tool_call")?.input, {
    query: agentTasks.find(({ id }) => id === "A3")?.input,
    top_k: 5,
  });
  const timeout = report.results.find(({ id }) => id === "A7");
  assert.equal(timeout?.status, "PASS");
  assert.equal(timeout.trace.filter(({ event }) => event === "weather_attempt").length, 3);

  const sequence = report.results.find(({ id }) => id === "A5")?.trace
    .filter(({ event }) => event === "tool_call" || event === "tool_result")
    .map(({ event, tool }) => `${event}:${tool}`);
  assert.deepEqual(sequence, [
    "tool_call:get_record",
    "tool_result:get_record",
    "tool_call:calculator",
    "tool_result:calculator",
  ]);
  const invalid = report.results.find(({ id }) => id === "A6")?.trace;
  assert.ok(invalid?.some(({ event, tool }) => event === "tool_error" && tool === "calculator"));
  assert.equal(invalid?.some(({ event, tool }) => event === "tool_result" && tool === "calculator"), false);
  const repairs = invalid?.find(({ event }) => event === "repairs")?.output;
  assert.ok(Array.isArray(repairs));
  assert.equal(repairs.length, 2);
  assert.equal(repairs.at(-1)?.exhausted, true);
  const citations = report.results.find(({ id }) => id === "A3")?.trace
    .find(({ event }) => event === "citations")?.output;
  assert.ok(Array.isArray(citations));
  assert.equal(citations[0]?.sourceFile, "js-intro.pdf");
  assert.equal(citations[0]?.pageNumber, 17);

  for (const [id, opened] of [["A8", false], ["A9", true]] as const) {
    const result = report.results.find((item) => item.id === id);
    assert.equal(result?.status, "PASS");
    const before = result.trace.find(({ event }) => event === "record_before_decision")?.output;
    const after = result.trace.find(({ event }) => event === "record_after_decision")?.output;
    assert.ok(before && typeof before === "object");
    assert.ok(after && typeof after === "object");
    assert.deepEqual(after, { ...before, opened });
    assert.ok(result.trace.findIndex(({ event }) => event === "approval_request") <
      result.trace.findIndex(({ event }) => event === "approval_decision"));
    assert.equal(result.trace.filter(({ event }) => event === "approved_execution").length, id === "A8" ? 1 : 0);
    const restored = result.trace.find(({ event }) => event === "record_restored")?.output;
    assert.ok(restored && typeof restored === "object");
    assert.equal("opened" in restored && restored.opened, false);
  }
});
