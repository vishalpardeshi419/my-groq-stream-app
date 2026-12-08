import assert from "node:assert/strict";
import test from "node:test";
import {
  cleanQuestionForRetrieval,
  getQuestionDecompositionRule,
  parseQuestionDecomposition,
  parseRerankOrder,
  parseRewrittenQuery,
  planQuestionForRetrieval,
} from "../lib/rag/experimental";
import { generateCitedDocumentAnswer } from "../lib/rag/answer-generation";

test("query rewrite parser normalizes one bounded query line", () => {
  assert.equal(
    parseRewrittenQuery('"JavaScript strict equality comparison operators"'),
    "JavaScript strict equality comparison operators",
  );
  assert.equal(
    parseRewrittenQuery("JavaScript\u0000 comparison\noperators"),
    "JavaScript comparison operators",
  );
  assert.throws(() => parseRewrittenQuery(""), /invalid search query/);
});

test("question cleanup removes pasted wrappers while preserving exact technical terms", () => {
  assert.equal(
    cleanQuestionForRetrieval('> Question: "What does typeof null return for NaN?"'),
    "What does typeof null return for NaN?",
  );
  assert.deepEqual(
    getQuestionDecompositionRule("What is the comparison operator equality?"),
    { shouldDecompose: false, reasons: [] },
  );
});

test("decomposition parser enforces one-to-four standalone queries", () => {
  assert.deepEqual(
    parseQuestionDecomposition(
      JSON.stringify({
        needs_split: true,
        sub_queries: ["What is NaN?", "What is typeof null?"],
      }),
    ),
    {
      needsSplit: true,
      subQueries: ["What is NaN?", "What is typeof null?"],
    },
  );
  assert.throws(
    () =>
      parseQuestionDecomposition(
        JSON.stringify({
          needs_split: true,
          sub_queries: [
            "One?",
            "Two?",
            "Three?",
            "Four?",
            "Five?",
          ],
        }),
      ),
    /invalid sub-queries/,
  );
});

test("break, continue, and loops are decomposed into focused standalone searches", async () => {
  let calls = 0;
  const plan = await planQuestionForRetrieval(
    "compare how break, continue, and loops in general control flow",
    {
      generate: async (system, prompt) => {
        calls += 1;
        assert.match(system, /Return JSON only/);
        assert.match(prompt, /break, continue, and loops/);
        return JSON.stringify({
          needs_split: true,
          sub_queries: [
            "What does the break statement do in a loop?",
            "What does the continue statement do in a loop?",
            "How do loops control program flow?",
          ],
        });
      },
    },
  );

  assert.equal(calls, 1);
  assert.equal(plan.ruleMatched, true);
  assert.equal(plan.decompositionAttempted, true);
  assert.equal(plan.decomposed, true);
  assert.equal(plan.fallback, false);
  assert.equal(plan.subQueries.length, 3);
  assert.match(plan.subQueries[0] ?? "", /\bbreak\b/);
  assert.match(plan.subQueries[1] ?? "", /\bcontinue\b/);
});

test("a covered and uncovered two-part question remains split without adding topics", async () => {
  const plan = await planQuestionForRetrieval(
    "Explain the ternary operator and promises",
    {
      generate: async () =>
        JSON.stringify({
          needs_split: true,
          sub_queries: [
            "How does the ternary operator choose a value?",
            "What are JavaScript promises?",
          ],
        }),
    },
  );

  assert.deepEqual(plan.subQueries, [
    "How does the ternary operator choose a value?",
    "What are JavaScript promises?",
  ]);
  assert.equal(plan.decomposed, true);
});

test("a single-topic question skips decomposition and preserves the query", async () => {
  let calls = 0;
  const plan = await planQuestionForRetrieval(
    "What does the unary plus operator do?",
    {
      generate: async () => {
        calls += 1;
        return "";
      },
    },
  );

  assert.equal(calls, 0);
  assert.equal(plan.decompositionAttempted, false);
  assert.deepEqual(plan.subQueries, ["What does the unary plus operator do?"]);
});

test("multiple questions trigger decomposition and invalid output falls back to the cleaned query", async () => {
  const question = 'Question: "What is NaN? What is typeof null?"';
  assert.equal(
    getQuestionDecompositionRule(cleanQuestionForRetrieval(question)).shouldDecompose,
    true,
  );

  const plan = await planQuestionForRetrieval(question, {
    generate: async () => "{invalid json",
  });
  assert.equal(plan.fallback, true);
  assert.equal(plan.errorType, "Error");
  assert.equal(plan.llmOutput, "{invalid json");
  assert.deepEqual(plan.subQueries, ["What is NaN? What is typeof null?"]);
});

test("decomposition provider failure falls back once without a second attempt", async () => {
  let calls = 0;
  const plan = await planQuestionForRetrieval("Explain x and y", {
    generate: async () => {
      calls += 1;
      throw new Error("provider unavailable");
    },
  });

  assert.equal(calls, 1);
  assert.equal(plan.fallback, true);
  assert.deepEqual(plan.subQueries, ["Explain x and y"]);
});

test("document answer retries once when the first response has no valid citation", async () => {
  const prompts: string[] = [];
  const generated = await generateCitedDocumentAnswer({
    question: "What is a refund?",
    requestId: "citation-retry",
    chunks: [{
      chunk_id: "returns",
      source_file: "policy.pdf",
      page_number: 4,
      section_title: "Returns",
      content: "Refunds are available within 30 days.",
    }],
    generate: async ({ system }) => {
      prompts.push(system);
      return prompts.length === 1
        ? "Refunds are available within 30 days."
        : "Refunds are available within 30 days [1].";
    },
  });

  assert.equal(prompts.length, 2);
  assert.match(prompts[1] ?? "", /Strict citation retry/);
  assert.equal(generated.answer, "Refunds are available within 30 days [1].");
  assert.equal(generated.citations[0]?.pageNumber, 4);
  assert.equal(generated.sourceLabel, "Document sources are listed below.");
});

test("document answer retries when one factual statement is uncited", async () => {
  let calls = 0;
  const generated = await generateCitedDocumentAnswer({
    question: "What is a refund?",
    requestId: "citation-completeness-retry",
    chunks: [{
      chunk_id: "returns",
      source_file: "policy.pdf",
      page_number: 4,
      section_title: "Returns",
      content: "Refunds are available within 30 days.",
    }],
    generate: async () => {
      calls += 1;
      return calls === 1
        ? "Refunds are available within 30 days [1]. They are always immediate."
        : "Refunds are available within 30 days [1].";
    },
  });

  assert.equal(calls, 2);
  assert.equal(
    generated.answer,
    "Refunds are available within 30 days [1].",
  );
  assert.equal(generated.citations.length, 1);
});

test("document answer fails citation verification after a retry still has uncited claims", async () => {
  let calls = 0;
  await assert.rejects(generateCitedDocumentAnswer({
    question: "What is a refund?",
    requestId: "citation-retry-fails",
    chunks: [{
      chunk_id: "returns",
      source_file: "policy.pdf",
      page_number: 4,
      section_title: "Returns",
      content: "Refunds are available within 30 days.",
    }],
    generate: async () => {
      calls += 1;
      return "Refunds are available within 30 days.";
    },
  }), /could not be verified with citations/);

  assert.equal(calls, 2);
});

test("rerank parser requires every candidate exactly once", () => {
  assert.deepEqual(
    parseRerankOrder(
      JSON.stringify({ ranking: ["chunk-b", "chunk-a"] }),
      ["chunk-a", "chunk-b"],
    ),
    ["chunk-b", "chunk-a"],
  );
  assert.deepEqual(
    parseRerankOrder(
      '```json\n{"ranking":["chunk-a"]}\n```',
      ["chunk-a"],
    ),
    ["chunk-a"],
  );
  assert.throws(
    () =>
      parseRerankOrder(
        JSON.stringify({ ranking: ["chunk-b", "chunk-b"] }),
        ["chunk-a", "chunk-b"],
      ),
    /unknown or incomplete/,
  );
  assert.throws(
    () =>
      parseRerankOrder(
        JSON.stringify({ ranking: ["chunk-b", "missing"] }),
        ["chunk-a", "chunk-b"],
      ),
    /unknown or incomplete/,
  );
  assert.throws(
    () => parseRerankOrder("not json", ["chunk-a"]),
    /malformed JSON/,
  );
});
