import type { ModelMessage } from "ai";
import { logStructuredEvent } from "@/lib/llm";

export type AgentToolCall = {
  toolCallId: string;
  toolName: string;
  input: unknown;
};

export type AgentModelResponse = {
  text: string;
  toolCalls: AgentToolCall[];
  assistantMessage: ModelMessage;
};

type ToolFailure = {
  ok: false;
  error: { message: string; retryable: boolean };
};

type AgentLoopOptions = {
  callModel: (messages: ModelMessage[], signal: AbortSignal) => Promise<AgentModelResponse>;
  executeTool: (name: string, input: unknown, signal: AbortSignal) => Promise<unknown>;
  makeToolResultMessage: (call: AgentToolCall, result: unknown) => ModelMessage;
  maxSteps?: number;
  timeoutMs?: number;
  summarizeInput?: (input: unknown) => string;
  summarizeResult?: (result: unknown) => string;
};

function stable(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stable).join(",")}]`;
  if (value && typeof value === "object") {
    return `{${Object.entries(value)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([key, item]) => `${JSON.stringify(key)}:${stable(item)}`)
      .join(",")}}`;
  }
  return JSON.stringify(value) ?? String(value);
}

function failure(error: unknown): ToolFailure {
  const item = error && typeof error === "object"
    ? error as { message?: unknown; retryable?: unknown }
    : undefined;
  return {
    ok: false,
    error: {
      message: typeof item?.message === "string"
        ? item.message.slice(0, 500)
        : "Tool execution failed.",
      retryable: item?.retryable === true,
    },
  };
}

function normalize(result: unknown) {
  if (
    result && typeof result === "object" && "ok" in result &&
    result.ok === false && "error" in result &&
    typeof result.error === "string"
  ) {
    return {
      ok: false as const,
      error: {
        message: result.error.slice(0, 500),
        retryable: "retryable" in result && result.retryable === true,
      },
    };
  }
  return result;
}

function isFailure(value: unknown): value is ToolFailure {
  return !!value && typeof value === "object" && "ok" in value &&
    value.ok === false && "error" in value && !!value.error &&
    typeof value.error === "object" && "message" in value.error &&
    typeof value.error.message === "string";
}

export async function runAgentLoop(
  requestId: string,
  initialMessages: ModelMessage[],
  options: AgentLoopOptions,
): Promise<{ answer: string; messages: ModelMessage[]; stopReason: string }> {
  const maxSteps = options.maxSteps ?? 6;
  const timeoutMs = options.timeoutMs ?? 15_000;
  const controller = new AbortController();
  let timedOut = false;
  let rejectDeadline: (error: Error) => void = () => {};
  const deadline = new Promise<never>((_, reject) => { rejectDeadline = reject; });
  const timer = setTimeout(() => {
    timedOut = true;
    const error = new Error("Agent run exceeded its time limit.");
    controller.abort(error);
    rejectDeadline(error);
  }, timeoutMs);
  const bounded = <T>(operation: Promise<T>) => Promise.race([operation, deadline]);
  const summarizeInput = options.summarizeInput ?? ((input: unknown) =>
    input && typeof input === "object" && !Array.isArray(input)
      ? `keys:${Object.keys(input).sort().join(",")}`
      : `${typeof input}`);
  const summarizeResult = options.summarizeResult ?? ((result: unknown) =>
    (JSON.stringify(result) ?? String(result)).slice(0, 400));
  const findings: string[] = [];
  let messages = [...initialMessages];
  let previousCall = "";
  const partial = (reason: string) =>
    `${findings.length ? `What I found:\n- ${findings.join("\n- ")}` : "I don't have a verified result yet."}\n\nStopped because ${reason}.`;

  try {
    for (let step = 1; step <= maxSteps; step += 1) {
      const started = Date.now();
      let response: AgentModelResponse;
      try {
        response = await bounded(options.callModel(messages, controller.signal));
      } catch (error) {
        logStructuredEvent("agent.loop.step", {
          requestId, step, tool: null, inputSummary: null,
          durationMs: Date.now() - started,
          outcome: timedOut ? "wall-clock-timeout" : "model-error",
        });
        if (!timedOut) throw error;
        return { answer: partial(`the ${Math.ceil(timeoutMs / 1_000)}-second time limit was reached`), messages, stopReason: "timeout" };
      }
      if (timedOut) {
        return { answer: partial(`the ${Math.ceil(timeoutMs / 1_000)}-second time limit was reached`), messages, stopReason: "timeout" };
      }
      messages = [...messages, response.assistantMessage];
      if (!response.toolCalls.length) {
        const complete = response.text.trim().length > 0;
        logStructuredEvent("agent.loop.step", {
          requestId, step, tool: null, inputSummary: null,
          durationMs: Date.now() - started,
          outcome: complete ? "final-answer" : "empty-response",
        });
        return complete
          ? { answer: response.text, messages, stopReason: "completed" }
          : { answer: partial("the model returned no final response"), messages, stopReason: "empty-response" };
      }

      const outcomes: string[] = [];
      let repeated = false;
      for (const call of response.toolCalls) {
        const key = `${call.toolName}:${stable(call.input)}`;
        let result: unknown;
        if (timedOut) {
          result = failure(new Error("Agent run timed out."));
          outcomes.push("wall-clock-timeout");
        } else if (repeated || key === previousCall) {
          result = failure(new Error("The same tool and input were repeated consecutively."));
          repeated = true;
          outcomes.push("repeated-call");
        } else {
          try {
            result = normalize(await bounded(
              options.executeTool(call.toolName, call.input, controller.signal),
            ));
            if (!isFailure(result)) findings.push(`${call.toolName}: ${summarizeResult(result)}`);
            outcomes.push(isFailure(result) ? "tool-error" : "tool-result");
          } catch (error) {
            result = failure(timedOut ? new Error("Agent run timed out.") : error);
            outcomes.push(timedOut ? "wall-clock-timeout" : "tool-error");
          }
        }
        previousCall = key;
        messages = [...messages, options.makeToolResultMessage(call, result)];
      }

      logStructuredEvent("agent.loop.step", {
        requestId, step,
        tool: response.toolCalls.map((call) => call.toolName),
        inputSummary: response.toolCalls.map((call) => summarizeInput(call.input)),
        durationMs: Date.now() - started,
        outcome: outcomes,
      });
      if (timedOut) return { answer: partial(`the ${Math.ceil(timeoutMs / 1_000)}-second time limit was reached`), messages, stopReason: "timeout" };
      if (repeated) return { answer: partial("a tool call was repeated"), messages, stopReason: "repeated-call" };
    }

    return { answer: partial(`the ${maxSteps}-step limit was reached`), messages, stopReason: "max-steps" };
  } finally {
    clearTimeout(timer);
  }
}
