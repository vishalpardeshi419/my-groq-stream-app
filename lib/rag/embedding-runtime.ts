import { GoogleGenAI } from "@google/genai";
import { RAG_EMBEDDING_DIMENSIONS, RAG_EMBEDDING_MODEL } from "./constants";

const EMBEDDING_BATCH_SIZE = 8;

type RetrievalTaskType = "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY";

export type EmbeddingRequestHooks = {
  beforeRequest?: () => Promise<void>;
  onRequest?: () => void;
  onRetry?: (attempt: number, status?: number) => void;
};

const EVALUATION_RETRY_OPTIONS = {
  attempts: 3,
  initialDelay: 1,
  maxDelay: 60,
  expBase: 2,
  jitter: 1,
  httpStatusCodes: [408, 429, 500, 502, 503, 504],
};

let client: GoogleGenAI | undefined;

export function createObservedGeminiFetch(
  hooks: EmbeddingRequestHooks,
  fetchImplementation: typeof fetch = globalThis.fetch,
): typeof fetch {
  let requestCount = 0;
  let previousStatus: number | undefined;

  return async (input, init) => {
    if (requestCount > 0) {
      hooks.onRetry?.(requestCount, previousStatus);
    }
    await hooks.beforeRequest?.();
    hooks.onRequest?.();
    requestCount += 1;

    try {
      const response = await fetchImplementation(input, init);
      previousStatus = response.status;
      return response;
    } catch (error) {
      previousStatus = undefined;
      throw error;
    }
  };
}

function getGeminiClient(hooks?: EmbeddingRequestHooks) {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey?.trim()) {
    throw new Error("GEMINI_API_KEY must be configured for document embeddings.");
  }

  if (hooks) {
    return new GoogleGenAI({
      apiKey,
      httpOptions: {
        retryOptions: EVALUATION_RETRY_OPTIONS,
        fetch: createObservedGeminiFetch(hooks),
      },
    });
  }

  client ??= new GoogleGenAI({ apiKey });
  return client;
}

export function normalizeEmbedding(vector: number[]) {
  if (
    vector.length !== RAG_EMBEDDING_DIMENSIONS ||
    vector.some((value) => !Number.isFinite(value))
  ) {
    throw new Error("Gemini returned an invalid embedding vector.");
  }

  const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
  if (!Number.isFinite(norm)) {
    throw new Error("Gemini returned an invalid embedding norm.");
  }
  return norm === 0 ? vector : vector.map((value) => value / norm);
}

async function embedBatch(
  texts: string[],
  taskType: RetrievalTaskType,
  hooks?: EmbeddingRequestHooks,
): Promise<number[][]> {
  if (texts.length === 0) return [];

  const response = await getGeminiClient(hooks).models.embedContent({
    model: RAG_EMBEDDING_MODEL,
    contents: texts,
    config: {
      taskType,
      outputDimensionality: RAG_EMBEDDING_DIMENSIONS,
    },
  });
  const embeddings = response.embeddings;
  if (!embeddings || embeddings.length !== texts.length) {
    throw new Error("Gemini returned an unexpected number of embeddings.");
  }

  return embeddings.map((embedding) => {
    if (!embedding.values) {
      throw new Error("Gemini returned an empty embedding.");
    }
    return normalizeEmbedding(embedding.values);
  });
}

export async function embedDocument(
  text: string,
  hooks?: EmbeddingRequestHooks,
): Promise<number[]> {
  const [embedding] = await embedBatch([text], "RETRIEVAL_DOCUMENT", hooks);
  if (!embedding) throw new Error("Gemini returned no document embedding.");
  return embedding;
}

export async function embedDocuments(
  texts: string[],
  hooks?: EmbeddingRequestHooks,
): Promise<number[][]> {
  const embeddings: number[][] = [];
  for (let offset = 0; offset < texts.length; offset += EMBEDDING_BATCH_SIZE) {
    embeddings.push(
      ...(await embedBatch(
        texts.slice(offset, offset + EMBEDDING_BATCH_SIZE),
        "RETRIEVAL_DOCUMENT",
        hooks,
      )),
    );
  }
  return embeddings;
}

export async function embedQuery(
  text: string,
  hooks?: EmbeddingRequestHooks,
): Promise<number[]> {
  const [embedding] = await embedBatch([text], "RETRIEVAL_QUERY", hooks);
  if (!embedding) throw new Error("Gemini returned no query embedding.");
  return embedding;
}
