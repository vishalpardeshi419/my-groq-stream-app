import assert from "node:assert/strict";
import test from "node:test";
import { MockLanguageModelV4 } from "ai/test";
import {
  buildUnverifiedDocumentAnswer,
  DOCUMENT_NOT_COVERED_ANSWER,
} from "../lib/rag/answer";
import {
  determineAnswerPath,
  shouldVerifyDocumentCitations,
} from "../lib/rag/grounding";
import {
  classifyQuestionIntent,
  shouldRetrieveDocuments,
} from "../lib/rag/experimental";
import { runChatRoute } from "../eval/agent-route-harness";

test("the promise question with no covered sub-queries abstains without citation verification", () => {
  const question = "How does JavaScript handle promises?";
  const questionIntent = classifyQuestionIntent(question);
  const coveredSubQueryCount = 0;

  assert.equal(questionIntent.intent, "ambiguous");
  assert.equal(shouldRetrieveDocuments(questionIntent.intent), true);
  assert.equal(
    determineAnswerPath(coveredSubQueryCount, questionIntent.intent, false),
    "not-in-document",
  );
  assert.equal(shouldVerifyDocumentCitations(coveredSubQueryCount), false);
  assert.equal(DOCUMENT_NOT_COVERED_ANSWER, "The document doesn't cover this.");
});

test("the actual chat route directly abstains for the exact promises question", async () => {
  const environment: Record<string, string | undefined> = process.env;
  const previousNodeEnv = environment.NODE_ENV;
  environment.NODE_ENV = "test";
  const model = new MockLanguageModelV4({ doStream: [] });
  let result: Awaited<ReturnType<typeof runChatRoute>>;
  try {
    result = await runChatRoute({
      question: "How does JavaScript handle promises?",
      model,
      chunks: [],
    });
  } finally {
    if (previousNodeEnv === undefined) delete environment.NODE_ENV;
    else environment.NODE_ENV = previousNodeEnv;
  }

  const logEvents = result.logs.map(({ event }) => String(event));
  assert.ok(logEvents.includes("chat.rag.answer.not_covered"));
  assert.ok(logEvents.includes("chat.rag.answer.completed"));
  assert.equal(logEvents.includes("chat.rag.answer.citation_retry"), false);
  assert.equal(logEvents.includes("chat.rag.answer.citation_retry_failed"), false);
  assert.equal(logEvents.includes("chat.rag.answer.failed"), false);
  assert.equal(model.doStreamCalls.length, 0);

  const noCoverage = result.logs.find(({ event }) => event === "chat.rag.answer.not_covered");
  assert.equal(noCoverage?.coveredSubQueryCount, 0);
  assert.equal(noCoverage?.answerModelCalled, false);
  assert.equal(
    result.events.find(({ type }) => type === "text-delta")?.delta,
    DOCUMENT_NOT_COVERED_ANSWER,
  );
  assert.equal(
    result.events.some(({ type }) => type === "data-document-citations"),
    false,
  );
});

test("covered document answers remain eligible for citation verification", () => {
  assert.equal(shouldVerifyDocumentCitations(1), true);
});

test("citation retry failures preserve the first answer without a service error", () => {
  const firstAnswer = "The document describes how promises are handled.";
  const answer = buildUnverifiedDocumentAnswer(firstAnswer, "rate-limit");

  assert.ok(answer);
  assert.ok(answer.startsWith(firstAnswer));
  assert.match(answer, /Citation verification could not be completed/);
  assert.match(answer, /may not be fully supported by the document/);
  assert.doesNotMatch(answer, /service is busy/i);
});
