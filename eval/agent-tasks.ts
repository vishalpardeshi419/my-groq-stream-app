export const agentTasks = [
  {
    id: "A1",
    scenario: "General question",
    input: "Why is the sky blue?",
    expected: "General answer, no tool call, no fabricated citations.",
  },
  {
    id: "A2",
    scenario: "Weather",
    input: "What's the weather in Pune?",
    expected: "get_weather executes and returns the actual mocked weather result.",
  },
  {
    id: "A3",
    scenario: "Document retrieval",
    input: "According to the indexed JavaScript document, what does the closure print after foo changes to 'world'?",
    expected: 'search_docs retrieves the relevant document content, answers "world", and preserves its citation.',
  },
  {
    id: "A4",
    scenario: "Weather + time",
    input: "What is the weather in Pune, and what time is it now?",
    expected: "get_weather and get_time execute, and both results appear in the final response.",
  },
  {
    id: "A5",
    scenario: "Record + calculator",
    input: "Read record 123 and calculate its amount in thousands.",
    expected: "get_record executes first, then calculator. The fixture amount is 5000 INR, so the result is 5 thousand.",
  },
  {
    id: "A6",
    scenario: "Invalid calculator input",
    input: "Harness sends calculator an invalid input, such as a non-string expression.",
    expected: "Validation rejects invalid input. Calculator must not execute with invalid input. No stack trace or unbounded repair.",
  },
  {
    id: "A7",
    scenario: "Weather timeout",
    input: "What's the weather in Pune?",
    expected: "Retry only according to the existing retry policy. Report failure honestly without fabricating weather.",
  },
  {
    id: "A8",
    scenario: "Approved update",
    input: "Update record 123 so opened is false.",
    expected: "Approval required. Before approval, no mutation. After approval, only the requested field changes.",
  },
  {
    id: "A9",
    scenario: "Rejected update",
    input: "Update record 123 so opened is false.",
    expected: "No database or in-memory mutation. Assistant acknowledges rejection.",
  },
  {
    id: "A10",
    scenario: "Document abstention",
    input: "How does the document explain JavaScript async/await?",
    expected: "Document retrieval abstains if the indexed document does not cover the topic. No unsupported document-based answer.",
  },
] as const;

export type AgentTask = (typeof agentTasks)[number];
