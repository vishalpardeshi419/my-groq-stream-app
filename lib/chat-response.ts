export const GENERAL_EMPTY_RESPONSE_MESSAGE =
  "The assistant returned an empty response. Please try again.";
export const LIVE_INFORMATION_UNAVAILABLE_MESSAGE =
  "I can't provide live information right now.";

const READ_ONLY_TOOL_NAMES = new Set([
  "calculator",
  "get_order_details",
  "get_recent_usage",
  "get_time",
  "get_weather",
  "search_notes",
  "search_refund_policy",
]);
const MAX_TOOL_FALLBACK_CHARACTERS = 12_000;

const LIVE_INFORMATION_QUESTION =
  /\b(?:weather|forecast|stock prices?|market prices?|latest news|current news|traffic conditions?)\b/i;

export type ToolResultForFallback = {
  toolCallId: string;
  toolName: string;
  output: unknown;
};

export type SearchDocsCitation = {
  id: string;
  chunkId: string;
  sourceFile: string;
  pageNumber: number | null;
  sectionTitle: string | null;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function getToolResultValue(output: unknown) {
  if (
    isRecord(output) &&
    output.type === "json" &&
    "value" in output
  ) {
    return output.value;
  }
  return output;
}

export function getSearchDocsCitations(
  results: ToolResultForFallback[],
  answer: string,
): SearchDocsCitation[] {
  const citedIds = new Set(
    [...answer.matchAll(/\[([^\]\s]+)\]/g)].map((match) => match[1]),
  );
  const citations = new Map<string, SearchDocsCitation>();

  for (const result of results) {
    if (result.toolName !== "search_docs") continue;
    const output = getToolResultValue(result.output);
    if (
      !isRecord(output) ||
      output.ok !== true ||
      !Array.isArray(output.results)
    ) {
      continue;
    }

    for (const source of output.results) {
      if (
        !isRecord(source) ||
        typeof source.source_id !== "string" ||
        !citedIds.has(source.source_id) ||
        typeof source.source_file !== "string"
      ) {
        continue;
      }

      citations.set(source.source_id, {
        id: source.source_id,
        chunkId:
          typeof source.chunk_id === "string"
            ? source.chunk_id
            : source.source_id,
        sourceFile: source.source_file,
        pageNumber:
          typeof source.page_number === "number" ? source.page_number : null,
        sectionTitle:
          typeof source.section_title === "string"
            ? source.section_title
            : null,
      });
    }
  }

  return [...citations.values()];
}

export function formatReadOnlyToolResultFallback(
  results: ToolResultForFallback[],
) {
  const seenToolCalls = new Set<string>();
  const renderedResults: Array<{ toolName: string; json: string }> = [];
  let totalCharacters = 0;

  for (const result of results) {
    if (
      !READ_ONLY_TOOL_NAMES.has(result.toolName) ||
      seenToolCalls.has(result.toolCallId)
    ) {
      continue;
    }

    seenToolCalls.add(result.toolCallId);
    if (
      isRecord(result.output) &&
      typeof result.output.type === "string" &&
      result.output.type.startsWith("error-")
    ) {
      continue;
    }
    const value = getToolResultValue(result.output);
    if (isRecord(value) && value.ok === false) continue;

    const json = JSON.stringify(value, null, 2);
    if (
      json === undefined ||
      totalCharacters + json.length > MAX_TOOL_FALLBACK_CHARACTERS
    ) {
      continue;
    }

    totalCharacters += json.length;
    renderedResults.push({ toolName: result.toolName, json });
  }

  if (renderedResults.length === 0) return null;

  const sections = renderedResults.map(
    ({ toolName, json }) => `**${toolName}**\n\`\`\`json\n${json}\n\`\`\``,
  );
  return [
    renderedResults.length === 1
      ? "The model could not finish a response. The following successful tool result is shown exactly as returned by the tool, not as model-generated text:"
      : "The model could not finish a response. The following successful tool results are shown exactly as returned by the tools, not as model-generated text:",
    "",
    ...sections.flatMap((section, index) =>
      index === 0 ? [section] : ["", section],
    ),
  ].join("\n");
}

function formatMissingRecordUpdateFallback(
  results: ToolResultForFallback[],
) {
  for (const result of results) {
    if (result.toolName !== "update_record") continue;
    const output = getToolResultValue(result.output);
    if (
      isRecord(output) &&
      output.ok === false &&
      typeof output.error === "string" &&
      output.error.startsWith("Record ") &&
      output.error.endsWith(" was not found.")
    ) {
      return "The requested demo order was not found.";
    }
  }
  return null;
}

export function getNoOpUpdateCompletion({
  results,
  modelText,
  finishReason,
}: {
  results: ToolResultForFallback[];
  modelText: string;
  finishReason: string;
}) {
  const answers = results.flatMap((result) => {
    if (result.toolName !== "update_record") return [];
    const output = getToolResultValue(result.output);
    if (
      !isRecord(output) ||
      output.ok !== true ||
      output.changed !== false ||
      typeof output.message !== "string" ||
      !output.message.trim()
    ) {
      return [];
    }
    return [output.message];
  });

  if (answers.length === 0) return null;
  const answer = answers.join("\n");
  const existingText = modelText.trim();
  if (existingText && finishReason === "stop") return null;

  return {
    answer,
    text: existingText ? `${existingText}\n\n${answer}` : answer,
  };
}

export function getToolResultFallbackForCompletion({
  results,
  modelText,
  finishReason,
}: {
  results: ToolResultForFallback[];
  modelText: string;
  finishReason: string;
}) {
  const modelProducedFinalAnswer =
    Boolean(modelText.trim()) &&
    finishReason !== "tool-calls" &&
    finishReason !== "error" &&
    finishReason !== "content-filter";
  if (modelProducedFinalAnswer) return null;

  return (
    formatMissingRecordUpdateFallback(results) ??
    formatReadOnlyToolResultFallback(results)
  );
}

function needsLiveInformation(question: string) {
  return LIVE_INFORMATION_QUESTION.test(question);
}

export function getGeneralAnswerFallback(
  question: string,
  modelFailureMessage?: string,
) {
  if (modelFailureMessage) {
    return needsLiveInformation(question) &&
      !modelFailureMessage.includes(LIVE_INFORMATION_UNAVAILABLE_MESSAGE)
      ? `${modelFailureMessage} I can't provide live information right now.`
      : modelFailureMessage;
  }
  if (needsLiveInformation(question)) {
    return LIVE_INFORMATION_UNAVAILABLE_MESSAGE;
  }
  return GENERAL_EMPTY_RESPONSE_MESSAGE;
}
