import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { loadEnvConfig } from "@next/env";
import { countTokens } from "gpt-tokenizer/model/gpt-oss-120b";
import { Pool, type PoolClient } from "pg";
import { z } from "zod";
import { parseDocument } from "../lib/rag/parse-document";
import { chunkDocumentSections } from "../lib/rag/chunking";
import {
  embedDocuments,
  embedQuery,
  type EmbeddingRequestHooks,
} from "../lib/rag/embedding-runtime";
import {
  ChunkSizeCache,
  createEvaluationPacer,
} from "../lib/rag/evaluation-support";
import {
  buildDocumentAnswerPrompt,
  mapAnswerCitations,
  NO_DOCUMENT_ANSWER,
} from "../lib/rag/answer";
import {
  rerankDocumentChunks,
  rewriteQueryForRetrieval,
} from "../lib/rag/experimental";
import {
  createEvaluationCitationDiagnostics,
  createEvaluationKeywordSearchErrorLog,
  createEvaluationKeywordSearchLog,
  createEvaluationRetrievalTrace,
  createEvaluationCitationSourceMapping,
  extractCitationLabels,
} from "../lib/rag/evaluation-trace";
import {
  searchRagChunksWithTrace,
  type RagSearchChunk,
} from "../lib/rag/search";
import { streamLlm } from "../lib/llm";
import {
  RAG_EMBEDDING_DIMENSIONS,
  RAG_EMBEDDING_MODEL,
} from "../lib/rag/constants";

type EvalQuestion = {
  id: string;
  question: string;
  expectedPages: number[];
  answerClaimGroups: string[][];
  mustAbstain?: boolean;
};

type EvalDataset = {
  source: string;
  sourceAttribution?: string;
  topK: number;
  chunkSizes: number[];
  questions: EvalQuestion[];
};

const evalDatasetSchema = z.object({
  source: z.string().min(1),
  sourceAttribution: z.string().optional(),
  topK: z.number().int().min(1).max(10),
  chunkSizes: z.array(z.number().int().min(1)).min(1),
  questions: z.array(
    z.object({
      id: z.string().min(1),
      question: z.string().min(1),
      expectedPages: z.array(z.number().int().positive()),
      answerClaimGroups: z.array(z.array(z.string().min(1))),
      mustAbstain: z.boolean().optional(),
    }).strict(),
  ).min(1),
}).strict().superRefine((dataset, context) => {
  if (!dataset.chunkSizes.includes(500)) {
    context.addIssue({
      code: "custom",
      message: "The evaluation must include the current 500-token baseline.",
      path: ["chunkSizes"],
    });
  }
  if (new Set(dataset.questions.map(({ id }) => id)).size !== dataset.questions.length) {
    context.addIssue({
      code: "custom",
      message: "Evaluation question IDs must be unique.",
      path: ["questions"],
    });
  }
  dataset.questions.forEach((question, index) => {
    if (question.mustAbstain && question.expectedPages.length !== 0) {
      context.addIssue({
        code: "custom",
        message: "Abstention cases cannot have expected source pages.",
        path: ["questions", index, "expectedPages"],
      });
    }
    if (!question.mustAbstain && question.expectedPages.length === 0) {
      context.addIssue({
        code: "custom",
        message: "Answerable questions need at least one expected source page.",
        path: ["questions", index, "expectedPages"],
      });
    }
  });
});

type EvalVariant = {
  name: string;
  chunkSize: number;
  strategy: "vector" | "hybrid";
  rewrite: boolean;
  rerank: boolean;
};

type CaseResult = {
  retrievalHit: boolean | null;
  answerCorrect: boolean;
  citationCorrect: boolean;
  latencyMs: number;
};

type CachedChunkVariant = {
  chunks: ReturnType<typeof chunkDocumentSections>;
  embeddings: number[][];
};

type EvaluationMetrics = {
  documentEmbeddingApiCalls: number;
  retryAttempts: number;
};

const EVAL_USER_ID = "00000000-0000-4000-8000-000000000001";
const EVAL_DOCUMENT_ID = "00000000-0000-4000-8000-000000000002";
const DEFAULT_EVALUATION_DELAY_MS = 10_000;
const datasetPath = resolve(process.cwd(), "eval/rag-js-intro.json");
const sourcePath = resolve(process.cwd(), "pdf/js-intro.pdf");

loadEnvConfig(process.cwd());

function assertDataset(value: unknown): EvalDataset {
  const parsed = evalDatasetSchema.safeParse(value);
  if (!parsed.success) {
    throw new Error("The RAG evaluation dataset is invalid.");
  }
  return parsed.data;
}

function vectorLiteral(vector: number[]) {
  return `[${vector.join(",")}]`;
}

function normalizedText(text: string) {
  return text.toLowerCase().replace(/\s+/g, " ").trim();
}

function isAnswerCorrect(answer: string, question: EvalQuestion) {
  if (question.mustAbstain) {
    return normalizedText(answer).includes(normalizedText(NO_DOCUMENT_ANSWER));
  }
  const normalizedAnswer = normalizedText(answer);
  return question.answerClaimGroups.every((alternatives) =>
    alternatives.some((claim) =>
      normalizedAnswer.includes(normalizedText(claim)),
    ),
  );
}

function summarize(results: CaseResult[]) {
  const orderedLatencies = results
    .map((result) => result.latencyMs)
    .sort((left, right) => left - right);
  const percentileIndex = Math.max(
    0,
    Math.ceil(orderedLatencies.length * 0.5) - 1,
  );
  const percent = (count: number, total: number) =>
    total === 0 ? 0 : Math.round((count / total) * 100);
  const retrievalResults = results.filter(
    (result) => result.retrievalHit !== null,
  );
  return {
    cases: results.length,
    retrievalHitRate: `${percent(
      retrievalResults.filter((item) => item.retrievalHit).length,
      retrievalResults.length,
    )}%`,
    answerCorrectness: `${percent(
      results.filter((item) => item.answerCorrect).length,
      results.length,
    )}%`,
    citationAccuracy: `${percent(
      results.filter((item) => item.citationCorrect).length,
      results.length,
    )}%`,
    medianLatencyMs: orderedLatencies[percentileIndex] ?? 0,
  };
}

async function setUpTemporaryTables(client: PoolClient) {
  await client.query("BEGIN");
  await client.query(`
    CREATE TEMP TABLE rag_documents (
      id uuid PRIMARY KEY,
      user_id text NOT NULL,
      source_file text NOT NULL,
      embedding_model text NOT NULL
    ) ON COMMIT DROP
  `);
  await client.query(`
    CREATE TEMP TABLE rag_chunks (
      id uuid PRIMARY KEY,
      document_id uuid NOT NULL,
      content text NOT NULL,
      token_count integer NOT NULL,
      page_number integer,
      section_title text,
      embedding vector(${RAG_EMBEDDING_DIMENSIONS}) NOT NULL,
      search_vector tsvector GENERATED ALWAYS AS (
        to_tsvector('simple'::regconfig, content)
      ) STORED
    ) ON COMMIT DROP
  `);
  await client.query(
    "CREATE INDEX rag_eval_search_vector_idx ON rag_chunks USING gin (search_vector)",
  );
}

async function loadChunkVariant(
  client: PoolClient,
  dataset: EvalDataset,
  sections: Awaited<ReturnType<typeof parseDocument>>,
  chunkSize: number,
  cache: ChunkSizeCache<CachedChunkVariant>,
  waitBeforeRequest: () => Promise<void>,
  metrics: EvaluationMetrics,
) {
  const requestHooks: EmbeddingRequestHooks = {
    beforeRequest: waitBeforeRequest,
    onRequest: () => {
      metrics.documentEmbeddingApiCalls += 1;
    },
    onRetry: (attempt, status) => {
      metrics.retryAttempts += 1;
      console.warn(JSON.stringify({
        event: "rag.eval.provider.retry",
        provider: "gemini",
        attempt,
        status,
      }));
    },
  };
  const { chunks, embeddings } = await cache.getOrCreate(chunkSize, async () => {
    const newChunks = chunkDocumentSections(sections, {
      chunkSizeTokens: chunkSize,
      overlapTokens: Math.floor(chunkSize * 0.15),
    });
    const newEmbeddings = await embedDocuments(
      newChunks.map((chunk) => chunk.text),
      requestHooks,
    );
    if (newChunks.length !== newEmbeddings.length) {
      throw new Error("The evaluation chunks and embeddings do not match.");
    }
    return { chunks: newChunks, embeddings: newEmbeddings };
  });

  await client.query("TRUNCATE rag_chunks, rag_documents");
  await client.query(
    `INSERT INTO rag_documents (id, user_id, source_file, embedding_model)
     VALUES ($1, $2, $3, $4)`,
    [EVAL_DOCUMENT_ID, EVAL_USER_ID, dataset.source.split("/").at(-1), RAG_EMBEDDING_MODEL],
  );

  const values: unknown[] = [];
  const placeholders = chunks.map((chunk, index) => {
    const offset = index * 7;
    values.push(
      randomUUID(),
      EVAL_DOCUMENT_ID,
      chunk.text,
      chunk.tokenCount,
      chunk.pageNumber,
      chunk.sectionTitle,
      vectorLiteral(embeddings[index]),
    );
    return `($${offset + 1}, $${offset + 2}, $${offset + 3}, $${offset + 4}, $${offset + 5}, $${offset + 6}, $${offset + 7}::vector)`;
  });
  await client.query(
    `INSERT INTO rag_chunks
       (id, document_id, content, token_count, page_number, section_title, embedding)
     VALUES ${placeholders.join(", ")}`,
    values,
  );
  return chunks.length;
}

async function answerFromChunks(
  requestId: string,
  question: EvalQuestion,
  chunks: RagSearchChunk[],
  requestHooks: {
    beforeProviderRequest: () => Promise<void>;
    onProviderRetry: (attempt: number, delayMs: number) => void;
  },
  onPromptBuilt?: (
    prompt: ReturnType<typeof buildDocumentAnswerPrompt>,
    requestId: string,
  ) => void,
  onAnswerGenerated?: (details: {
    requestId: string;
    generatedAnswer: string;
    provider: string | null;
    model: string | null;
  }) => void,
) {
  const prompt = buildDocumentAnswerPrompt(chunks);
  const { system, sources } = prompt;
  onPromptBuilt?.(prompt, requestId);
  let responseProvider: string | null = null;
  let responseModel: string | null = null;
  const result = streamLlm({
    requestId,
    chatId: requestId,
    estimatedInputTokens: countTokens(`${system}\n${question.question}`),
    system,
    messages: [{ role: "user", content: question.question }],
    maxOutputTokens: 512,
    onFinish: ({ steps }) => {
      const model = steps.at(-1)?.model;
      if (model) {
        responseProvider = model.provider;
        responseModel = model.modelId;
      }
    },
    ...requestHooks,
  });
  let generated = "";
  for await (const delta of result.textStream) generated += delta;
  onAnswerGenerated?.({
    requestId,
    generatedAnswer: generated,
    provider: responseProvider,
    model: responseModel,
  });
  const mappedAnswer = mapAnswerCitations(generated, sources);
  return {
    ...mappedAnswer,
    requestId,
    generated,
    provider: responseProvider,
    model: responseModel,
    sources,
  };
}

async function evaluateVariant(
  client: PoolClient,
  dataset: EvalDataset,
  questions: EvalQuestion[],
  variant: EvalVariant,
  sections: Awaited<ReturnType<typeof parseDocument>>,
  cache: ChunkSizeCache<CachedChunkVariant>,
  waitBeforeRequest: (onWait?: (milliseconds: number) => void) => Promise<void>,
  metrics: EvaluationMetrics,
  traceEvaluation: boolean,
) {
  const chunkCount = await loadChunkVariant(
    client,
    dataset,
    sections,
    variant.chunkSize,
    cache,
    () => waitBeforeRequest(),
    metrics,
  );
  const results: CaseResult[] = [];

  for (const question of questions) {
    const requestId = randomUUID();
    const startedAt = performance.now();
    let excludedDelayMs = 0;
    const waitForQuestionRequest = () =>
      waitBeforeRequest((milliseconds) => {
        excludedDelayMs += milliseconds;
      });
    const modelRequestHooks = {
      beforeProviderRequest: waitForQuestionRequest,
      onProviderRetry: () => {
        metrics.retryAttempts += 1;
      },
    };
    let searchQuery = question.question;
    if (variant.rewrite) {
      searchQuery = await rewriteQueryForRetrieval(question.question, modelRequestHooks);
    }
    const embedding = await embedQuery(searchQuery, {
      beforeRequest: waitForQuestionRequest,
      onRetry: (attempt, status) => {
        metrics.retryAttempts += 1;
        console.warn(JSON.stringify({
          event: "rag.eval.provider.retry",
          provider: "gemini",
          attempt,
          status,
        }));
      },
    });
    const { results: candidates, trace: searchTrace } =
      await searchRagChunksWithTrace(client, {
        userId: EVAL_USER_ID,
        query: searchQuery,
        embedding,
        topK: dataset.topK,
        candidateCount: variant.rerank ? 20 : dataset.topK,
        strategy: variant.strategy,
      }, traceEvaluation
        ? {
            onResults: (details) => {
              console.info(JSON.stringify(
                createEvaluationKeywordSearchLog({
                  ...details,
                  requestId,
                  questionId: question.id,
                  variantName: variant.name,
                }),
              ));
            },
            onError: (details) => {
              console.error(JSON.stringify(
                createEvaluationKeywordSearchErrorLog({
                  ...details,
                  requestId,
                  questionId: question.id,
                  variantName: variant.name,
                }),
              ));
            },
          }
        : undefined);
    let chunks = candidates.slice(0, dataset.topK);
    if (variant.rerank) {
      chunks = await rerankDocumentChunks(
        question.question,
        candidates,
        dataset.topK,
        modelRequestHooks,
      );
    }
    const answer = await answerFromChunks(
      requestId,
      question,
      chunks,
      modelRequestHooks,
      traceEvaluation
        ? (prompt, requestId) => {
            console.info(JSON.stringify(createEvaluationRetrievalTrace({
              requestId,
              variant,
              question,
              searchQuery,
              topK: dataset.topK,
              searchTrace,
              promptChunks: chunks,
              prompt,
            })));
            console.info(JSON.stringify(createEvaluationCitationSourceMapping({
              requestId,
              variantName: variant.name,
              questionId: question.id,
              sources: prompt.sources,
            })));
          }
        : undefined,
      traceEvaluation
        ? ({ requestId, generatedAnswer, provider, model }) => {
            const labels = extractCitationLabels(generatedAnswer);
            console.info(JSON.stringify({
              event: "rag.eval.answer.generated",
              requestId,
              questionId: question.id,
              variant: variant.name,
              provider,
              model,
              generatedAnswer,
              containsCitationMarkers: labels.length > 0,
            }));
          }
        : undefined,
    );
    const retrievalHit =
      question.expectedPages.length === 0
        ? null
        : chunks.some((chunk) =>
            question.expectedPages.includes(chunk.page_number ?? -1),
          );
    const citationCorrect = question.mustAbstain
      ? answer.citations.length === 0 &&
        normalizedText(answer.answer).includes(
          normalizedText(NO_DOCUMENT_ANSWER),
        )
      : answer.citations.some((citation) =>
          question.expectedPages.includes(citation.pageNumber ?? -1),
        );
    if (traceEvaluation) {
      console.info(JSON.stringify(createEvaluationCitationDiagnostics({
        requestId: answer.requestId,
        questionId: question.id,
        variantName: variant.name,
        generatedAnswer: answer.generated,
        parsedAnswer: answer.answer,
        extractedCitations: answer.citations,
        sources: answer.sources,
        expectedSourceFile: dataset.source.split("/").at(-1) ?? dataset.source,
        expectedPages: question.expectedPages,
        mustAbstain: question.mustAbstain ?? false,
        citationCorrect,
      })));
    }
    results.push({
      retrievalHit,
      answerCorrect: isAnswerCorrect(answer.answer, question),
      citationCorrect,
      latencyMs: Math.round(performance.now() - startedAt - excludedDelayMs),
    });
  }

  return {
    variant: variant.name,
    chunkCount,
    ...summarize(results),
    cases: results,
  };
}

async function main() {
  if (!process.env.GEMINI_API_KEY || !process.env.GROQ_API_KEY) {
    throw new Error("GEMINI_API_KEY and GROQ_API_KEY are required for live RAG evaluation.");
  }
  const dataset = assertDataset(
    JSON.parse(await readFile(datasetPath, "utf8")) as unknown,
  );
  const limitArgument = process.argv.find((argument) =>
    argument.startsWith("--limit="),
  );
  const delayArgument = process.argv.find((argument) =>
    argument.startsWith("--delay-ms="),
  );
  const limit = limitArgument
    ? Number(limitArgument.slice("--limit=".length))
    : dataset.questions.length;
  const delayMs = delayArgument
    ? Number(delayArgument.slice("--delay-ms=".length))
    : DEFAULT_EVALUATION_DELAY_MS;
  const traceEvaluation = process.argv.includes("--trace");
  if (!Number.isInteger(limit) || limit < 1) {
    throw new Error("--limit must be a positive integer.");
  }
  if (!Number.isInteger(delayMs) || delayMs < 0) {
    throw new Error("--delay-ms must be a non-negative integer.");
  }
  const questions = dataset.questions.slice(0, limit);
  const sections = await parseDocument("pdf", await readFile(sourcePath));
  const variants: EvalVariant[] = [
    { name: "Vector-only baseline", chunkSize: 500, strategy: "vector", rewrite: false, rerank: false },
    { name: "Hybrid RRF", chunkSize: 500, strategy: "hybrid", rewrite: false, rerank: false },
    { name: "+ Reranker", chunkSize: 500, strategy: "hybrid", rewrite: false, rerank: true },
    { name: "+ Query rewrite", chunkSize: 500, strategy: "hybrid", rewrite: true, rerank: false },
    ...dataset.chunkSizes
      .filter((size) => size !== 500)
      .map((size) => ({
        name: `Hybrid RRF, ${size}-token chunks`,
        chunkSize: size,
        strategy: "hybrid" as const,
        rewrite: false,
        rerank: false,
      })),
  ];
  const pool = new Pool({
    connectionString:
      process.env.DATABASE_URL ??
      "postgresql://postgres:postgres@localhost:5432/rag_db",
    max: 1,
  });
  const client = await pool.connect();
  const cache = new ChunkSizeCache<CachedChunkVariant>();
  const metrics: EvaluationMetrics = {
    documentEmbeddingApiCalls: 0,
    retryAttempts: 0,
  };
  const waitBeforeRequest = createEvaluationPacer(delayMs);
  try {
    await setUpTemporaryTables(client);
    if (traceEvaluation) {
      console.info(
        "Detailed retrieval traces are enabled and will include document text sent to the answer model.",
      );
    }
    const report = [];
    for (const variant of variants) {
      console.info(`Running evaluation variant: ${variant.name}`);
      report.push(
        await evaluateVariant(
          client,
          dataset,
          questions,
          variant,
          sections,
          cache,
          waitBeforeRequest,
          metrics,
          traceEvaluation,
        ),
      );
    }
    console.table(
      report.map((entry) => ({
        variant: entry.variant,
        chunkCount: entry.chunkCount,
        cases: entry.cases.length,
        retrievalHitRate: entry.retrievalHitRate,
        answerCorrectness: entry.answerCorrectness,
        citationAccuracy: entry.citationAccuracy,
        medianLatencyMs: entry.medianLatencyMs,
      })),
    );
    console.info(JSON.stringify(report, null, 2));
  } finally {
    console.info(JSON.stringify({
      event: "rag.eval.api_usage",
      documentEmbeddingApiCalls: metrics.documentEmbeddingApiCalls,
      cachedEmbeddingReuses: cache.cachedReuses,
      retryAttempts: metrics.retryAttempts,
    }));
    await client.query("ROLLBACK");
    client.release();
    await pool.end();
  }
}

main().catch((error: unknown) => {
  console.error("RAG evaluation failed.", error);
  process.exitCode = 1;
});
