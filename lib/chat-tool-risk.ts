export const CHAT_TOOL_RISK_CLASSIFICATION = {
  get_time: "read-only",
  calculator: "read-only",
  search_notes: "read-only",
  get_weather: "read-only",
  get_recent_usage: "read-only",
  search_docs: "read-only",
  search_refund_policy: "read-only",
  get_order_details: "read-only",
  get_record: "read-only",
  list_records: "read-only",
  update_record: "reversible-write",
  refund_order: "external-action",
  report_tool_error: "internal",
} as const;

export type ChatToolRiskClass =
  (typeof CHAT_TOOL_RISK_CLASSIFICATION)[keyof typeof CHAT_TOOL_RISK_CLASSIFICATION];

export function getChatToolRiskClass(toolName: string): ChatToolRiskClass {
  if (Object.hasOwn(CHAT_TOOL_RISK_CLASSIFICATION, toolName)) {
    return CHAT_TOOL_RISK_CLASSIFICATION[
      toolName as keyof typeof CHAT_TOOL_RISK_CLASSIFICATION
    ];
  }
  return "external-action";
}

export function requiresChatToolApproval(toolName: string) {
  const riskClass = getChatToolRiskClass(toolName);
  return riskClass === "reversible-write" || riskClass === "external-action";
}
