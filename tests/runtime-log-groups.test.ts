import assert from "node:assert/strict";
import test from "node:test";
import type { RuntimeLogEntry } from "@/lib/runtime-logs";
import { groupRuntimeLogs } from "@/lib/runtime-log-groups";
import {
  deriveStageElapsedMs,
  measurementState,
  shouldRetrievalStageBeSkipped,
} from "@/lib/request-traces";

function log(
  id: string,
  timestamp: string,
  event: string,
  properties: Record<string, unknown> = {},
): RuntimeLogEntry {
  return { id, timestamp, event, ...properties };
}

test("planning elapsed time distinguishes zero and non-zero work", () => {
  assert.equal(deriveStageElapsedMs(100, 100), 0);
  assert.equal(deriveStageElapsedMs(100, 125), 25);
  assert.equal(deriveStageElapsedMs(125, 100), 0);
});

test("stage states distinguish measured zero, skipped, and unknown", () => {
  assert.deepEqual(measurementState("measured", 0), { state: "measured", ms: 0 });
  assert.deepEqual(measurementState("measured", null), { state: "unknown", ms: null });
  assert.deepEqual(measurementState("skipped", 1122), { state: "skipped", ms: null });
  assert.deepEqual(measurementState("unknown", null), { state: "unknown", ms: null });
});

test("retrieval remains measured when child retrieval operations executed", () => {
  assert.equal(shouldRetrievalStageBeSkipped({
    retrievalMs: 1122,
    embeddingState: "measured",
    vectorSearchState: "measured",
    keywordSearchState: "measured",
  }), false);
  assert.equal(shouldRetrievalStageBeSkipped({
    retrievalMs: null,
    embeddingState: "skipped",
    vectorSearchState: "skipped",
    keywordSearchState: "skipped",
  }), true);
});

test("groups request events newest-first and keeps each request chronological", () => {
  const groups = groupRuntimeLogs([
    log("old-finish", "2026-01-01T10:00:02.000Z", "chat.question.completed", {
      requestId: "old",
      originalQuestion: "Older question",
      status: "completed",
      latencyMs: 1200,
    }),
    log("new-start", "2026-01-01T10:01:00.000Z", "chat.question.intent", {
      requestId: "new",
      originalQuestion: "Latest question",
    }),
    log("old-start", "2026-01-01T10:00:00.000Z", "chat.question.intent", {
      requestId: "old",
      originalQuestion: "Older question",
    }),
    log("new-finish", "2026-01-01T10:01:03.000Z", "chat.question.completed", {
      requestId: "new",
      originalQuestion: "Latest question",
      status: "completed",
      latencyMs: 3000,
    }),
  ]);

  assert.deepEqual(groups.map((group) => group.id), ["new", "old"]);
  assert.equal(groups[0]?.question, "Latest question");
  assert.equal(groups[0]?.latencyMs, 3000);
  assert.deepEqual(
    groups[1]?.events.map((entry) => entry.id),
    ["old-start", "old-finish"],
  );
});

test("derives failed, timed-out, abstained, and completed request statuses", () => {
  const groups = groupRuntimeLogs([
    log("done", "2026-01-01T10:00:00.000Z", "chat.question.completed", {
      requestId: "done",
      status: "completed",
    }),
    log("failed", "2026-01-01T10:00:01.000Z", "chat.rag.answer.completed", {
      requestId: "failed",
      answerPath: "error",
      status: "failed",
    }),
    log("timeout", "2026-01-01T10:00:02.000Z", "agent.run.wall_clock_exceeded", {
      requestId: "timeout",
    }),
    log("abstain", "2026-01-01T10:00:03.000Z", "chat.rag.answer.completed", {
      requestId: "abstain",
      answerPath: "not-in-document",
      status: "completed",
    }),
  ]);
  const statusById = new Map(groups.map((group) => [group.id, group.status]));

  assert.equal(statusById.get("done"), "completed");
  assert.equal(statusById.get("failed"), "failed");
  assert.equal(statusById.get("timeout"), "timed out");
  assert.equal(statusById.get("abstain"), "abstained");
});

test("puts entries without a request ID in one Other events group", () => {
  const groups = groupRuntimeLogs([
    log("orphan-2", "2026-01-01T10:00:02.000Z", "server.started"),
    log("orphan-1", "2026-01-01T10:00:01.000Z", "server.ready"),
    log("request", "2026-01-01T10:00:03.000Z", "llm.request.started", {
      requestId: "request",
    }),
  ]);
  const other = groups.find((group) => group.id === "other-events");

  assert.equal(other?.question, "Other events");
  assert.deepEqual(
    other?.events.map((entry) => entry.id),
    ["orphan-1", "orphan-2"],
  );
});

test("summarizes tool calls separately from execution retries", () => {
  const [group] = groupRuntimeLogs([
    log("question", "2026-01-01T10:00:00.000Z", "chat.question.intent", {
      requestId: "tools",
      originalQuestion: "Check weather and calculate",
    }),
    log("call-1", "2026-01-01T10:00:01.000Z", "llm.tool.call", {
      requestId: "tools",
      toolCallId: "weather-1",
      toolName: "get_weather",
    }),
    log("call-1-duplicate", "2026-01-01T10:00:01.100Z", "llm.tool.call", {
      requestId: "tools",
      toolCallId: "weather-1",
      toolName: "get_weather",
    }),
    log("call-2", "2026-01-01T10:00:02.000Z", "llm.tool.call", {
      requestId: "tools",
      toolCallId: "weather-2",
      toolName: "get_weather",
    }),
    log("weather-attempt-1", "2026-01-01T10:00:02.100Z", "agent.tool.started", {
      requestId: "tools",
      toolName: "get_weather",
    }),
    log("weather-attempt-2", "2026-01-01T10:00:02.200Z", "agent.tool.started", {
      requestId: "tools",
      toolName: "get_weather",
    }),
    log("weather-attempt-3", "2026-01-01T10:00:02.300Z", "agent.tool.started", {
      requestId: "tools",
      toolName: "get_weather",
    }),
    log("calculator-attempt", "2026-01-01T10:00:03.000Z", "agent.tool.started", {
      requestId: "tools",
      toolName: "calculator",
    }),
    log("approval-call", "2026-01-01T10:00:04.000Z", "llm.tool.call", {
      requestId: "tools",
      toolCallId: "update-record-1",
      toolName: "update_record",
    }),
  ]);

  assert.deepEqual(group?.toolUsage, [
    { toolName: "calculator", callCount: 1, attemptCount: 1 },
    { toolName: "get_weather", callCount: 2, attemptCount: 3 },
    { toolName: "update_record", callCount: 1, attemptCount: 0 },
  ]);
});
