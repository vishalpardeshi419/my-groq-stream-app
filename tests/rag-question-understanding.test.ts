import assert from "node:assert/strict";
import test from "node:test";
import {
  classifyQuestionIntent,
  getMixedDocumentWeatherQuestion,
  parseQuestionDecomposition,
  planQuestionForRetrieval,
  shouldRetrieveDocuments,
  type QuestionIntent,
} from "../lib/rag/experimental";
import { GENERAL_MODE_INSTRUCTIONS } from "../lib/prompts";
import {
  GENERAL_EMPTY_RESPONSE_MESSAGE,
  formatReadOnlyToolResultFallback,
  getGeneralAnswerFallback,
  getToolResultFallbackForCompletion,
  LIVE_INFORMATION_UNAVAILABLE_MESSAGE,
} from "../lib/chat-response";
import {
  DOCUMENT_RELEVANCE_THRESHOLD,
  determineAnswerPath,
  evaluateGroundedSubQueries,
  isDocumentRelevant,
  shouldUseGeneralFallback,
} from "../lib/rag/grounding";
import {
  buildDocumentAnswerPrompt,
} from "../lib/rag/answer";
import { generateCitedDocumentAnswer } from "../lib/rag/answer-generation";

function makeChunk(input: {
  chunk_id: string;
  source_file: string;
  page_number: number | null;
  section_title: string | null;
  content: string;
  similarity: number;
}) {
  return {
    chunk_id: input.chunk_id,
    source_file: input.source_file,
    page_number: input.page_number,
    section_title: input.section_title,
    content: input.content,
    similarity: input.similarity,
  };
}

test("general sky, record reads, and explicitly indexed documents use the intended routes", () => {
  assert.equal(classifyQuestionIntent("Why is the sky blue?").intent, "general");
  assert.equal(classifyQuestionIntent("Read record 123 and calculate its amount in thousands.").intent, "tool");
  assert.equal(
    classifyQuestionIntent("According to the indexed JavaScript document, what does the closure print after foo changes to 'world'?").intent,
    "document",
  );
  assert.equal(classifyQuestionIntent("Why is the sky blue according to the document?").intent, "document");
  assert.equal(classifyQuestionIntent("What is a closure?").intent, "ambiguous");
});

test("Test 1: Simple document question - one retrieval query, grounded answer, citations", async () => {
  const question = "What is a closure?";
  const intent = classifyQuestionIntent(question);
  assert.equal(intent.intent, "ambiguous");
  assert.equal(intent.reason, "ambiguous");
  assert.equal(shouldRetrieveDocuments(intent.intent), true);

  const plan = await planQuestionForRetrieval(question, {
    generate: async () =>
      JSON.stringify({ needs_split: false, sub_queries: ["What is a closure?"] }),
  });
  assert.ok(!plan.decompositionAttempted);
  assert.deepEqual(plan.subQueries, ["What is a closure?"]);

  const results = [
    {
      query: "What is a closure?",
      candidates: [
        makeChunk({
          chunk_id: "closure-chunk",
          source_file: "js-intro.pdf",
          page_number: 12,
          section_title: "Closures",
          content:
            "A closure is a function that remembers its lexical scope even when executed outside that scope.",
          similarity: 0.82,
        }),
      ],
    },
  ];
  const evaluation = evaluateGroundedSubQueries(results, 5);
  assert.deepEqual(evaluation.coveredSubQueries, ["What is a closure?"]);
  assert.deepEqual(evaluation.uncoveredSubQueries, []);
  assert.equal(evaluation.chunks.length, 1);

  const path = determineAnswerPath(
    evaluation.coveredSubQueries.length,
    intent.intent,
    false,
  );
  assert.equal(path, "document");

  const prompt = buildDocumentAnswerPrompt(evaluation.chunks, {
    coveredSubQueries: evaluation.coveredSubQueries,
    uncoveredSubQueries: evaluation.uncoveredSubQueries,
  });
  assert.match(prompt.system, /Answer using ONLY the numbered context chunks/);
  assert.match(prompt.system, /must not use your general training knowledge/);
  assert.match(prompt.system, /\[1\] Source: js-intro\.pdf \(page 12, Closures\)/);
});

test("Test 2: Multi-part document question - multiple sub-queries, merged results, citations", async () => {
  const question = "Compare break, continue, and loops.";
  const intent = classifyQuestionIntent(question);
  assert.equal(intent.intent, "ambiguous");

  const plan = await planQuestionForRetrieval(question, {
    generate: async () =>
      JSON.stringify({
        needs_split: true,
        sub_queries: [
          "What does the break statement do in JavaScript?",
          "What does the continue statement do in JavaScript?",
          "How do for, while, and do-while loops control execution?",
          "How do break and continue affect normal loop execution?",
        ],
      }),
  });
  assert.equal(plan.decompositionAttempted, true);
  assert.equal(plan.decomposed, true);
  assert.equal(plan.subQueries.length, 4);

  const results = [
    {
      query: plan.subQueries[0],
      candidates: [
        makeChunk({
          chunk_id: "break-chunk",
          source_file: "js-intro.pdf",
          page_number: 10,
          section_title: "Loop Control",
          content: "The break statement exits the nearest enclosing loop or switch statement.",
          similarity: 0.84,
        }),
      ],
    },
    {
      query: plan.subQueries[1],
      candidates: [
        makeChunk({
          chunk_id: "continue-chunk",
          source_file: "js-intro.pdf",
          page_number: 10,
          section_title: "Loop Control",
          content: "The continue statement skips the rest of the current loop iteration and proceeds to the next one.",
          similarity: 0.82,
        }),
      ],
    },
    {
      query: plan.subQueries[2],
      candidates: [
        makeChunk({
          chunk_id: "loops-chunk",
          source_file: "js-intro.pdf",
          page_number: 9,
          section_title: "Loops",
          content: "for, while, and do-while loops repeat a block of code while a condition is true.",
          similarity: 0.76,
        }),
      ],
    },
    {
      query: plan.subQueries[3],
      candidates: [],
    },
  ];
  const evaluation = evaluateGroundedSubQueries(results, 5);
  assert.deepEqual(evaluation.coveredSubQueries, [
    plan.subQueries[0],
    plan.subQueries[1],
    plan.subQueries[2],
  ]);
  assert.deepEqual(evaluation.uncoveredSubQueries, [plan.subQueries[3]]);
  assert.equal(evaluation.chunks.length, 3);

  const path = determineAnswerPath(
    evaluation.coveredSubQueries.length,
    intent.intent,
    false,
  );
  assert.equal(path, "document");

  const prompt = buildDocumentAnswerPrompt(evaluation.chunks, {
    coveredSubQueries: evaluation.coveredSubQueries,
    uncoveredSubQueries: evaluation.uncoveredSubQueries,
  });
  assert.match(prompt.system, /What does the break statement do in JavaScript\?/);
  assert.match(
    prompt.system,
    /What does the continue statement do in JavaScript\?/,
  );
  assert.match(prompt.system, /How do for, while, and do-while loops control execution\?/);
  assert.match(
    prompt.system,
    /Answer only covered sub-queries\. For uncovered sub-queries,/,
  );
});

test("Test 3: Partially supported question - answer supported parts, identify missing", async () => {
  const question = "How do this, closures, and hoisting interact?";
  const intent = classifyQuestionIntent(question);
  assert.equal(intent.intent, "ambiguous");

  const plan = await planQuestionForRetrieval(question, {
    generate: async () =>
      JSON.stringify({
        needs_split: true,
        sub_queries: [
          "How does JavaScript's this keyword work?",
          "What are closures in JavaScript?",
          "What does the document explain about hoisting?",
          "Does the document explain interactions between these concepts?",
        ],
      }),
  });
  assert.equal(plan.decompositionAttempted, true);
  assert.equal(plan.subQueries.length, 4);

  const results = [
    {
      query: plan.subQueries[0],
      candidates: [
        makeChunk({
          chunk_id: "this-chunk",
          source_file: "js-intro.pdf",
          page_number: 5,
          section_title: "this Keyword",
          content: "The this keyword refers to the object that the function is a property of.",
          similarity: 0.81,
        }),
      ],
    },
    {
      query: plan.subQueries[1],
      candidates: [
        makeChunk({
          chunk_id: "closure-chunk",
          source_file: "js-intro.pdf",
          page_number: 12,
          section_title: "Closures",
          content: "A closure is a function that remembers its lexical scope.",
          similarity: 0.79,
        }),
      ],
    },
    {
      query: plan.subQueries[2],
      candidates: [],
    },
    {
      query: plan.subQueries[3],
      candidates: [],
    },
  ];
  const evaluation = evaluateGroundedSubQueries(results, 5);
  assert.deepEqual(evaluation.coveredSubQueries, [
    plan.subQueries[0],
    plan.subQueries[1],
  ]);
  assert.deepEqual(evaluation.uncoveredSubQueries, [
    plan.subQueries[2],
    plan.subQueries[3],
  ]);
  assert.equal(evaluation.chunks.length, 2);

  const prompt = buildDocumentAnswerPrompt(evaluation.chunks, {
    coveredSubQueries: evaluation.coveredSubQueries,
    uncoveredSubQueries: evaluation.uncoveredSubQueries,
  });
  assert.match(
    prompt.system,
    /What does the document explain about hoisting\?/,
  );
  assert.match(
    prompt.system,
    /Does the document explain interactions between these concepts\?/,
  );
  assert.match(
    prompt.system,
    /Answer only covered sub-queries\. For uncovered sub-queries,/,
  );
});

test("Test 4: Unsupported document question - document-not-covered, no general fallback", async () => {
  const question = "How does JavaScript handle async/await?";
  const intent = classifyQuestionIntent(question);
  assert.equal(intent.intent, "ambiguous");

  const plan = await planQuestionForRetrieval(question, {
    generate: async () =>
      JSON.stringify({
        needs_split: false,
        sub_queries: ["How does JavaScript handle async/await?"],
      }),
  });
  assert.equal(plan.decompositionAttempted, false);
  assert.deepEqual(plan.subQueries, ["How does JavaScript handle async/await?"]);

  const results = [
    {
      query: plan.subQueries[0],
      candidates: [],
    },
  ];
  const evaluation = evaluateGroundedSubQueries(results, 5);
  assert.deepEqual(evaluation.coveredSubQueries, []);
  assert.deepEqual(evaluation.uncoveredSubQueries, [
    "How does JavaScript handle async/await?",
  ]);
  assert.equal(evaluation.chunks.length, 0);

  // Document intent + no coverage = not-in-document, NOT general
  const docIntent: QuestionIntent = "document";
  const path = determineAnswerPath(0, docIntent, false);
  assert.equal(path, "not-in-document");

  // Even with generalMode enabled, document intent should NOT fall back to general
  const pathWithGeneral = determineAnswerPath(0, docIntent, true);
  assert.equal(pathWithGeneral, "not-in-document");

  // Ambiguous intent + no coverage + no generalMode = not-in-document
  const ambiguousPath = determineAnswerPath(0, intent.intent, false);
  assert.equal(ambiguousPath, "not-in-document");

  // Ambiguous intent + no coverage + generalMode = general (user explicitly opted in)
  const ambiguousWithGeneral = determineAnswerPath(0, intent.intent, true);
  assert.equal(ambiguousWithGeneral, "general");

  // shouldUseGeneralFallback must return false for document intent
  assert.equal(shouldUseGeneralFallback(docIntent, true, 0), false);
  assert.equal(shouldUseGeneralFallback(docIntent, true, 5), false);

  const prompt = buildDocumentAnswerPrompt([], {
    coveredSubQueries: [],
    uncoveredSubQueries: evaluation.uncoveredSubQueries,
  });
  assert.match(prompt.system, /How does JavaScript handle async\/await\?/);
  assert.match(
    prompt.system,
    /state exactly "The document doesn't cover JavaScript handle async\/await\."/,
  );
});

test("Test 5: Unrelated general question - general mode only when explicitly permitted", () => {
  const question = "What is the weather in Pune?";
  const intent = classifyQuestionIntent(question);
  assert.equal(intent.intent, "general");
  assert.equal(intent.reason, "unrelated-general");
  assert.equal(shouldRetrieveDocuments(intent.intent), false);

  // General intent: always general, no document retrieval needed
  const pathNoGeneral = determineAnswerPath(0, intent.intent, false);
  assert.equal(pathNoGeneral, "general");
  const pathWithGeneral = determineAnswerPath(0, intent.intent, true);
  assert.equal(pathWithGeneral, "general");

  // shouldUseGeneralFallback for general intent
  assert.equal(shouldUseGeneralFallback(intent.intent, true, 0), true);
  assert.equal(shouldUseGeneralFallback(intent.intent, false, 0), false);

  // Ambiguous intent + generalMode = general (user explicitly opted in)
  const ambiguousIntent: QuestionIntent = "ambiguous";
  assert.equal(
    determineAnswerPath(0, ambiguousIntent, false),
    "not-in-document",
  );
  assert.equal(determineAnswerPath(0, ambiguousIntent, true), "general");
});

test("document-only, weather-only, and mixed document/weather requests route separately", () => {
  const mixedQuestion =
    "What does the document say about closures, and what's the weather in Pune?";
  const mixedIntent = classifyQuestionIntent(mixedQuestion);
  assert.equal(mixedIntent.intent, "document");
  assert.deepEqual(getMixedDocumentWeatherQuestion(mixedQuestion), {
    documentQuestion: "What does the document say about closures?",
    weatherLocation: "Pune",
  });

  const documentQuestion = "What does the document say about closures?";
  assert.equal(classifyQuestionIntent(documentQuestion).intent, "document");
  assert.equal(getMixedDocumentWeatherQuestion(documentQuestion), null);

  const weatherQuestion = "What's the weather in Pune?";
  assert.equal(classifyQuestionIntent(weatherQuestion).intent, "general");
  assert.equal(getMixedDocumentWeatherQuestion(weatherQuestion), null);
});

test("standalone greetings route to general chat without document citation checks", () => {
  for (const greeting of ["Hi", "Hello!", "Hey there."]) {
    const intent = classifyQuestionIntent(greeting);
    assert.equal(intent.intent, "general");
    assert.equal(intent.reason, "casual-greeting");
    assert.equal(determineAnswerPath(0, intent.intent, false), "general");
  }

  assert.equal(classifyQuestionIntent("Hi, what is a closure?").intent, "ambiguous");
});

test("order and record lookups use the tool-enabled route instead of RAG", () => {
  const questions = [
    "Show me the details of demo order 123.",
    "Check the status of record 123.",
    "Update record 123 so it is marked delivered.",
  ];

  for (const question of questions) {
    const intent = classifyQuestionIntent(question);
    assert.equal(intent.intent, "tool");
    assert.equal(intent.reason, "application-data");
    assert.equal(shouldRetrieveDocuments(intent.intent), false);
    assert.equal(determineAnswerPath(1, intent.intent, false), "general");
  }

  assert.equal(
    classifyQuestionIntent("What details should an order form contain?").intent,
    "ambiguous",
  );
});

test("mixed document and order questions retain RAG decomposition", async () => {
  const question =
    "According to the uploaded document, compare its refund policy with demo order 123.";
  const intent = classifyQuestionIntent(question);

  assert.equal(intent.intent, "document");
  assert.equal(shouldRetrieveDocuments(intent.intent), true);

  const plan = await planQuestionForRetrieval(question, {
    generate: async () =>
      JSON.stringify({
        needs_split: true,
        sub_queries: [
          "What refund policy does the uploaded document describe?",
          "What are the details of demo order 123?",
        ],
      }),
  });

  assert.equal(plan.decompositionAttempted, true);
  assert.equal(plan.decomposed, true);
  assert.equal(plan.subQueries.length, 2);
  assert.equal(
    determineAnswerPath(1, intent.intent, false),
    "document",
  );
});

test("General mode simple question has a non-empty error when generation is empty", () => {
  const question = "What is 2 + 2?";
  const intent = classifyQuestionIntent(question);

  assert.equal(determineAnswerPath(0, intent.intent, true), "general");
  assert.equal(
    getGeneralAnswerFallback(question),
    GENERAL_EMPTY_RESPONSE_MESSAGE,
  );
  assert.notEqual(getGeneralAnswerFallback(question).trim(), "");
  assert.equal(
    getGeneralAnswerFallback(
      question,
      "The assistant encountered an unexpected error. Please try again.",
    ),
    "The assistant encountered an unexpected error. Please try again.",
  );
});

test("Weather question routes general and an empty model response disclaims live data", () => {
  const question = "what is weather in pune";
  const intent = classifyQuestionIntent(question);

  assert.equal(intent.intent, "general");
  assert.equal(determineAnswerPath(0, intent.intent, false), "general");
  assert.equal(
    getGeneralAnswerFallback(question),
    LIVE_INFORMATION_UNAVAILABLE_MESSAGE,
  );
  assert.equal(
    getGeneralAnswerFallback(
      question,
      "The service is busy, please try again shortly.",
    ),
    "The service is busy, please try again shortly. I can't provide live information right now.",
  );
  assert.equal(
    getGeneralAnswerFallback(
      question,
      "The assistant encountered an unexpected error. Please try again.",
    ),
    "The assistant encountered an unexpected error. Please try again. I can't provide live information right now.",
  );
  assert.equal(
    getGeneralAnswerFallback(
      question,
      "The service is busy, please try again shortly. I can't provide live information right now.",
    ),
    "The service is busy, please try again shortly. I can't provide live information right now.",
  );
});

test("successful read-only weather results are preserved when the model cannot finish", () => {
  const weatherResult = {
    ok: true,
    location: "Pune, IN",
    temperature: 26.75,
    temperatureUnit: "C",
    description: "clear sky",
    humidityPercent: 38,
    windSpeed: 2.82,
    windSpeedUnit: "m/s",
  };
  const results = [
    {
      toolCallId: "weather-call",
      toolName: "get_weather",
      output: { type: "json", value: weatherResult },
    },
  ];

  const fallback = getToolResultFallbackForCompletion({
    results,
    modelText: "",
    finishReason: "tool-calls",
  });

  assert.ok(fallback);
  assert.match(fallback, /successful tool result/);
  assert.match(fallback, /not as model-generated text/);
  assert.ok(fallback.includes(JSON.stringify(weatherResult, null, 2)));
  assert.equal(fallback.includes("general-knowledge answer"), false);
});

test("a missing-record update result is surfaced if model continuation fails", () => {
  const fallback = getToolResultFallbackForCompletion({
    results: [
      {
        toolCallId: "missing-order-call",
        toolName: "update_record",
        output: {
          ok: false,
          error: "Record 999 was not found.",
          code: "tool-error",
          retryable: false,
        },
      },
    ],
    modelText: "",
    finishReason: "error",
  });

  assert.equal(fallback, "The requested demo order was not found.");
});

test("tool-result fallback skips failed, side-effecting, duplicate, and oversized outputs", () => {
  const fallback = formatReadOnlyToolResultFallback([
    {
      toolCallId: "failed-weather",
      toolName: "get_weather",
      output: { ok: false, error: "Weather provider unavailable" },
    },
    {
      toolCallId: "refund-call",
      toolName: "refund_order",
      output: { ok: true, orderId: "order-1", refunded: true },
    },
    {
      toolCallId: "large-note",
      toolName: "search_notes",
      output: { note: "too large ".repeat(2_000) },
    },
  ]);
  assert.equal(fallback, null);

  const deduplicated = formatReadOnlyToolResultFallback([
    {
      toolCallId: "weather-call",
      toolName: "get_weather",
      output: { ok: true, temperature: 26.75 },
    },
    {
      toolCallId: "weather-call",
      toolName: "get_weather",
      output: { ok: true, temperature: 99 },
    },
  ]);
  assert.ok(deduplicated);
  assert.match(deduplicated, /26\.75/);
  assert.doesNotMatch(deduplicated, /99/);
});

test("a completed model answer takes precedence over tool-result fallback", () => {
  const fallback = getToolResultFallbackForCompletion({
    results: [
      {
        toolCallId: "weather-call",
        toolName: "get_weather",
        output: { ok: true, temperature: 26.75 },
      },
    ],
    modelText: "It is 26.75 C and clear in Pune.",
    finishReason: "stop",
  });
  assert.equal(fallback, null);
});

test("Test 6: Retrieval failure - service error, not document-not-covered", async () => {
  // When the decomposition LLM fails, planQuestionForRetrieval falls back
  // to the cleaned query instead of throwing. The error type is recorded.
  const plan = await planQuestionForRetrieval("Explain x and y", {
    generate: async () => {
      throw new Error("Database connection failed");
    },
  });
  assert.equal(plan.fallback, true);
  assert.equal(plan.errorType, "Error");
  assert.deepEqual(plan.subQueries, ["Explain x and y"]);
  assert.equal(plan.decomposed, false);

  // When the LLM generation fails, generateCitedDocumentAnswer propagates the error
  let generationThrew = false;
  try {
    await generateCitedDocumentAnswer({
      question: "What is a closure?",
      requestId: "test-1",
      chunks: [
        makeChunk({
          chunk_id: "chunk-a",
          source_file: "doc.pdf",
          page_number: 1,
          section_title: null,
          content: "A closure is a function.",
          similarity: 0.82,
        }),
      ],
      generate: async () => {
        throw new Error("Provider rate limit exceeded");
      },
    });
  } catch (error) {
    generationThrew = true;
    assert.match(error instanceof Error ? error.message : String(error), /Provider rate limit exceeded/);
  }
  assert.equal(generationThrew, true);
});

test("Test 7: Model rate-limit failure - clear service error, no false abstention", async () => {
  // A rate-limit error during answer generation must not produce
  // "The document doesn't cover this." It must be surfaced as a service error.
  let rateLimitThrew = false;
  try {
    await generateCitedDocumentAnswer({
      question: "What is a closure?",
      requestId: "test-rate-limit",
      chunks: [
        makeChunk({
          chunk_id: "chunk-a",
          source_file: "doc.pdf",
          page_number: 1,
          section_title: null,
          content: "A closure is a function.",
          similarity: 0.82,
        }),
      ],
      generate: async () => {
        const err = new Error("Rate limit exceeded");
        Object.assign(err, { statusCode: 429 });
        throw err;
      },
    });
  } catch (error) {
    rateLimitThrew = true;
    const message = error instanceof Error ? error.message : String(error);
    assert.match(message, /Rate limit exceeded/);
  }
  assert.equal(rateLimitThrew, true);
});

test("Test 8: Query decomposition validation - malformed, empty, excessive, irrelevant rejected", async () => {
  // Empty sub-queries are rejected
  assert.throws(() =>
    parseQuestionDecomposition(
      JSON.stringify({ needs_split: true, sub_queries: ["", "valid?"] }),
    ),
    /invalid sub-queries/,
  );

  // More than 4 sub-queries are rejected by Zod schema
  assert.throws(() =>
    parseQuestionDecomposition(
      JSON.stringify({
        needs_split: true,
        sub_queries: ["one?", "two?", "three?", "four?", "five?"],
      }),
    ),
    /invalid sub-queries/,
  );

  // needs_split=false with multiple sub-queries is rejected
  assert.throws(() =>
    parseQuestionDecomposition(
      JSON.stringify({ needs_split: false, sub_queries: ["one?", "two?"] }),
    ),
    /invalid sub-queries/,
  );

  // needs_split=true with a single sub-query is rejected
  assert.throws(() =>
    parseQuestionDecomposition(
      JSON.stringify({ needs_split: true, sub_queries: ["one?"] }),
    ),
    /invalid sub-queries/,
  );

  // Malformed JSON is rejected
  assert.throws(() => parseQuestionDecomposition("{invalid json"), /malformed JSON/);

  // planQuestionForRetrieval falls back safely when decomposition output is invalid
  const plan = await planQuestionForRetrieval("Explain x and y", {
    generate: async () => "{invalid json",
  });
  assert.equal(plan.fallback, true);
  assert.deepEqual(plan.subQueries, ["Explain x and y"]);
  assert.equal(plan.decomposed, false);

  const irrelevantPlan = await planQuestionForRetrieval(
    "Explain closures and hoisting",
    {
      generate: async () =>
        JSON.stringify({
          needs_split: true,
          sub_queries: [
            "What is the weather in Pune?",
            "How does async/await work?",
          ],
        }),
    },
  );
  assert.equal(irrelevantPlan.fallback, true);
  assert.deepEqual(irrelevantPlan.subQueries, [
    "Explain closures and hoisting",
  ]);
  assert.match(irrelevantPlan.errorType ?? "", /Error/);
});

test("Routing: document intent never silently falls to general even when retrieval scores are low", () => {
  const docIntent: QuestionIntent = "document";
  const ambiguousIntent: QuestionIntent = "ambiguous";

  // Not covered, document intent, generalMode on -> still not-in-document
  assert.equal(determineAnswerPath(0, docIntent, true), "not-in-document");
  // Not covered, document intent, generalMode off -> not-in-document
  assert.equal(determineAnswerPath(0, docIntent, false), "not-in-document");
  // Covered, document intent -> document
  assert.equal(determineAnswerPath(1, docIntent, false), "document");

  // Not covered, ambiguous intent, generalMode off -> not-in-document
  assert.equal(determineAnswerPath(0, ambiguousIntent, false), "not-in-document");
  // Not covered, ambiguous intent, generalMode on -> general (explicit opt-in)
  assert.equal(determineAnswerPath(0, ambiguousIntent, true), "general");

  // shouldUseGeneralFallback returns false for document intent regardless of generalMode
  assert.equal(shouldUseGeneralFallback(docIntent, true, 0), false);
  assert.equal(shouldUseGeneralFallback(docIntent, true, 5), false);
});

test("Relevance threshold boundary: 0.55 is covered, 0.549 is not", () => {
  assert.equal(isDocumentRelevant(DOCUMENT_RELEVANCE_THRESHOLD), true);
  assert.equal(isDocumentRelevant(DOCUMENT_RELEVANCE_THRESHOLD - 0.001), false);
  assert.equal(isDocumentRelevant(0.55), true);
  assert.equal(isDocumentRelevant(0.549), false);
});

test("Test 9: Unrelated general question stays general even when retrieval finds matches", () => {
  const question = "What is the weather in Pune?";
  const intent = classifyQuestionIntent(question);
  assert.equal(intent.intent, "general");
  assert.equal(intent.reason, "unrelated-general");

  // General intent always routes to general path
  assert.equal(determineAnswerPath(0, intent.intent, false), "general");
  assert.equal(determineAnswerPath(0, intent.intent, true), "general");
  assert.equal(determineAnswerPath(5, intent.intent, false), "general");
  assert.equal(determineAnswerPath(5, intent.intent, true), "general");

  // shouldUseGeneralFallback for general intent
  assert.equal(shouldUseGeneralFallback(intent.intent, true, 0), true);
  assert.equal(shouldUseGeneralFallback(intent.intent, false, 0), false);
  assert.equal(shouldUseGeneralFallback(intent.intent, true, 3), false);
});

test("Test 10: General mode permits document citations only from retrieved sources and disclaims unavailable live data", () => {
  assert.equal(
    GENERAL_MODE_INSTRUCTIONS.includes(
      "You do not have access to live or real-time information unless you call a tool",
    ),
    true,
  );
  assert.equal(
    GENERAL_MODE_INSTRUCTIONS.includes(
      "say that you cannot provide live information rather than guessing",
    ),
    true,
  );
  assert.equal(
    GENERAL_MODE_INSTRUCTIONS.includes(
      "Answer from general knowledge unless the user asks about uploaded documents and you successfully call search_docs",
    ),
    true,
  );
  assert.equal(
    GENERAL_MODE_INSTRUCTIONS.includes(
      "cite only its exact source_id values for claims supported by those excerpts",
    ),
    true,
  );
  assert.equal(
    GENERAL_MODE_INSTRUCTIONS.includes(
      "never invent citations or treat an empty/failed search as document evidence",
    ),
    true,
  );
});