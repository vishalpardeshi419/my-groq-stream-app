import type { RuntimeLogEntry } from "@/lib/runtime-logs";

export type RuntimeLogGroupStatus =
  | "completed"
  | "failed"
  | "timed out"
  | "abstained"
  | "in progress"
  | "other";

export type RuntimeLogToolUsage = {
  toolName: string;
  callCount: number;
  attemptCount: number;
};

export type RuntimeLogGroup = {
  id: string;
  requestId?: string;
  question: string;
  timestamp: string;
  latencyMs: number | null;
  status: RuntimeLogGroupStatus;
  toolUsage: RuntimeLogToolUsage[];
  events: RuntimeLogEntry[];
};

function getToolUsage(events: RuntimeLogEntry[]): RuntimeLogToolUsage[] {
  const usage = new Map<
    string,
    { callIds: Set<string>; callsWithoutId: number; attempts: number }
  >();

  for (const entry of events) {
    const toolName =
      typeof entry.toolName === "string" ? entry.toolName : undefined;
    if (!toolName) continue;

    const summary = usage.get(toolName) ?? {
      callIds: new Set<string>(),
      callsWithoutId: 0,
      attempts: 0,
    };
    if (entry.event === "llm.tool.call") {
      if (typeof entry.toolCallId === "string") {
        summary.callIds.add(entry.toolCallId);
      } else {
        summary.callsWithoutId += 1;
      }
    } else if (entry.event === "agent.tool.started") {
      summary.attempts += 1;
    }
    usage.set(toolName, summary);
  }

  return [...usage.entries()]
    .map(([toolName, summary]) => {
      const callCount = summary.callIds.size + summary.callsWithoutId;
      return {
        toolName,
        callCount: callCount || summary.attempts,
        attemptCount: summary.attempts,
      };
    })
    .filter((summary) => summary.callCount > 0)
    .sort((left, right) => left.toolName.localeCompare(right.toolName));
}

function timestampValue(entry: Pick<RuntimeLogEntry, "timestamp">) {
  const timestamp = Date.parse(entry.timestamp);
  return Number.isNaN(timestamp) ? 0 : timestamp;
}

function getQuestionEntry(events: RuntimeLogEntry[]) {
  const priority = new Map([
    ["chat.question.intent", 0],
    ["chat.question.routing", 1],
    ["chat.question.completed", 2],
    ["chat.rag.answer.completed", 3],
  ]);
  return events
    .filter(
      (entry) =>
        typeof entry.originalQuestion === "string" &&
        entry.originalQuestion.trim().length > 0,
    )
    .sort(
      (left, right) =>
        (priority.get(String(left.event)) ?? 4) -
          (priority.get(String(right.event)) ?? 4) ||
        timestampValue(left) - timestampValue(right),
    )[0];
}

function getGroupStatus(
  events: RuntimeLogEntry[],
  isOtherGroup: boolean,
): RuntimeLogGroupStatus {
  if (isOtherGroup) return "other";

  if (
    events.some(
      (entry) =>
        entry.event === "agent.run.wall_clock_exceeded" ||
        String(entry.event).toLowerCase().includes("timeout") ||
        (typeof entry.status === "string" &&
          entry.status.toLowerCase().includes("timed out")),
    )
  ) {
    return "timed out";
  }

  if (
    events.some(
      (entry) =>
        entry.event === "chat.rag.answer.completed" &&
        entry.answerPath === "not-in-document",
    )
  ) {
    return "abstained";
  }

  const terminalEvents = events
    .filter(
      (entry) =>
        entry.event === "chat.question.completed" ||
        entry.event === "chat.rag.answer.completed" ||
        entry.event === "chat.rag.retrieval.failed" ||
        (entry.event === "chat.message.persisted" &&
          entry.role === "assistant") ||
        entry.event === "llm.request.metrics",
    )
    .sort((left, right) => timestampValue(right) - timestampValue(left));
  const terminal = terminalEvents[0];
  const status =
    typeof terminal?.status === "string"
      ? terminal.status.toLowerCase()
      : "";

  if (status === "completed") return "completed";
  if (
    status === "failed" ||
    status === "aborted" ||
    status === "cancelled" ||
    status === "rejected"
  ) {
    return "failed";
  }
  if (terminal?.event.endsWith(".failed")) return "failed";
  if (terminal?.event.endsWith(".completed")) return "completed";
  return "in progress";
}

function getLatencyMs(events: RuntimeLogEntry[]) {
  const priority = (entry: RuntimeLogEntry) => {
    if (
      entry.event === "chat.question.completed" ||
      entry.event === "chat.rag.answer.completed" ||
      entry.event === "chat.rag.retrieval.failed"
    ) {
      return 0;
    }
    if (
      entry.event === "chat.message.persisted" &&
      entry.role === "assistant"
    ) {
      return 1;
    }
    if (entry.event === "llm.request.metrics") return 2;
    return 3;
  };
  const latencyEvent = events
    .filter((entry) => typeof entry.latencyMs === "number")
    .sort(
      (left, right) =>
        priority(left) - priority(right) ||
        timestampValue(right) - timestampValue(left),
    )[0];
  return typeof latencyEvent?.latencyMs === "number"
    ? latencyEvent.latencyMs
    : null;
}

export function groupRuntimeLogs(logs: RuntimeLogEntry[]): RuntimeLogGroup[] {
  const requestGroups = new Map<string, RuntimeLogEntry[]>();
  const otherEvents: RuntimeLogEntry[] = [];
  const groups: Array<{ group: RuntimeLogGroup; sortTimestamp: number }> = [];

  for (const entry of logs) {
    if (typeof entry.requestId !== "string" || !entry.requestId.trim()) {
      otherEvents.push(entry);
      continue;
    }
    const events = requestGroups.get(entry.requestId) ?? [];
    events.push(entry);
    requestGroups.set(entry.requestId, events);
  }

  for (const [requestId, events] of requestGroups) {
    const chronologicalEvents = events
      .slice()
      .sort((left, right) => timestampValue(left) - timestampValue(right));
    const questionEntry = getQuestionEntry(chronologicalEvents);
    const firstEvent = chronologicalEvents[0];
    const group: RuntimeLogGroup = {
        id: requestId,
        requestId,
        question:
          typeof questionEntry?.originalQuestion === "string"
            ? questionEntry.originalQuestion
            : `Request ${requestId}`,
        timestamp: questionEntry?.timestamp ?? firstEvent?.timestamp ?? "",
        latencyMs: getLatencyMs(chronologicalEvents),
        status: getGroupStatus(chronologicalEvents, false),
        toolUsage: getToolUsage(chronologicalEvents),
        events: chronologicalEvents,
      };
    groups.push({
      group,
      sortTimestamp: timestampValue(questionEntry ?? firstEvent ?? { timestamp: "" }),
    });
  }

  if (otherEvents.length > 0) {
    const chronologicalEvents = otherEvents
      .slice()
      .sort((left, right) => timestampValue(left) - timestampValue(right));
    const latestEvent = chronologicalEvents.at(-1);
    groups.push({
      group: {
        id: "other-events",
        question: "Other events",
        timestamp: latestEvent?.timestamp ?? "",
        latencyMs: getLatencyMs(chronologicalEvents),
        status: getGroupStatus(chronologicalEvents, true),
        toolUsage: getToolUsage(chronologicalEvents),
        events: chronologicalEvents,
      },
      sortTimestamp: timestampValue(latestEvent ?? { timestamp: "" }),
    });
  }

  return groups
    .sort((left, right) => right.sortTimestamp - left.sortTimestamp)
    .map(({ group }) => group);
}
