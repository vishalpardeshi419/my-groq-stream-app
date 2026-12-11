export const SYSTEM_PROMPTS = {
  defaultAssistant:
    "You are a helpful, fast, and polite AI assistant. Answer directly without conversational fluff.",
  codeExpert:
    "You are an expert TypeScript engineer. Provide clean, well-typed code solutions with brief explanations.",
} as const;

export const GENERAL_MODE_INSTRUCTIONS =
  "This answer is based on general knowledge, not uploaded documents or document retrieval. Do not include document citations or numbered source markers. You do not have access to live or real-time information unless you call a tool. If a question requires current data (such as weather, stock prices, or news) and you cannot retrieve it through a tool, say that you cannot provide live information rather than guessing.";