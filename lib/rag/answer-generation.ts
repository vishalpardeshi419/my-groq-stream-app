import { countTokens } from "gpt-tokenizer/model/gpt-oss-120b";
import { logStructuredEvent, streamLlm } from "@/lib/llm";
import {
  buildDocumentAnswerPrompt,
  CitationVerificationError,
  hasUncitedFactualStatements,
  mapAnswerCitations,
  NO_DOCUMENT_ANSWER,
} from "./answer";

type AnswerChunk = {
  chunk_id: string;
  source_file: string;
  page_number: number | null;
  section_title: string | null;
  content: string;
};

type GenerateAnswerText = (input: {
  system: string;
  question: string;
  requestId: string;
  signal?: AbortSignal;
}) => Promise<string>;

const generateWithLlm: GenerateAnswerText = async (input) => {
  const result = streamLlm({
    requestId: input.requestId,
    chatId: input.requestId,
    estimatedInputTokens: countTokens(`${input.system}\n${input.question}`),
    system: input.system,
    messages: [{ role: "user", content: input.question }],
    abortSignal: input.signal,
    modelPurpose: "answer",
  });
  let answer = "";
  for await (const delta of result.textStream) answer += delta;
  return answer;
};

export async function generateCitedDocumentAnswer(input: {
  question: string;
  chunks: AnswerChunk[];
  requestId: string;
  signal?: AbortSignal;
  coveredSubQueries?: string[];
  uncoveredSubQueries?: string[];
  generate?: GenerateAnswerText;
}) {
  const generate = input.generate ?? generateWithLlm;
  const promptOptions = {
    coveredSubQueries: input.coveredSubQueries,
    uncoveredSubQueries: input.uncoveredSubQueries,
  };
  const prompt = buildDocumentAnswerPrompt(input.chunks, promptOptions);
  const firstAnswer = await generate({
    system: prompt.system,
    question: input.question,
    requestId: input.requestId,
    signal: input.signal,
  });
  let mapped = mapAnswerCitations(firstAnswer, prompt.sources);
  let retriedForCitations = false;

  if (
    mapped.citations.length === 0 ||
    hasUncitedFactualStatements(mapped.answer)
  ) {
    retriedForCitations = true;
    logStructuredEvent("rag.answer.citation_retry", {
      requestId: input.requestId,
      reason: "document-answer-had-no-valid-citations",
    });
    const strictPrompt = buildDocumentAnswerPrompt(input.chunks, {
      ...promptOptions,
      strictCitationRetry: true,
    });
    const retryAnswer = await generate({
      system: strictPrompt.system,
      question: input.question,
      requestId: input.requestId,
      signal: input.signal,
    });
    mapped = mapAnswerCitations(retryAnswer, strictPrompt.sources);
  }

  if (
    hasUncitedFactualStatements(mapped.answer) ||
    (mapped.citations.length === 0 &&
      mapped.answer !== NO_DOCUMENT_ANSWER)
  ) {
    throw new CitationVerificationError();
  }

  return {
    answer: mapped.citations.length > 0 ? mapped.answer : NO_DOCUMENT_ANSWER,
    citations: mapped.citations,
    retriedForCitations,
    sourceLabel:
      mapped.citations.length > 0
        ? "Document sources are listed below."
        : "No document source used.",
  };
}
