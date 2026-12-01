import { randomUUID } from "node:crypto";
import { countTokens } from "gpt-tokenizer/model/gpt-oss-120b";
import { z } from "zod";
import { auth } from "@/lib/auth";
import { streamLlm } from "@/lib/llm";
import {
  buildDocumentAnswerPrompt,
  mapAnswerCitations,
  NO_DOCUMENT_ANSWER,
} from "@/lib/rag/answer";
import { embedQuery } from "@/lib/rag/embeddings";
import { searchDocumentChunks } from "@/lib/rag/store";

const answerSchema = z.object({
  query: z.string().trim().min(1).max(1_000),
});

export async function POST(request: Request) {
  let userId: string;
  try {
    const session = await auth.api.getSession({ headers: request.headers });
    if (!session) {
      return Response.json(
        { error: "Sign in to ask questions about your documents." },
        { status: 401 },
      );
    }
    userId = session.user.id;
  } catch (error) {
    console.error(
      JSON.stringify({
        event: "rag.answer.authentication.failed",
        errorType: error instanceof Error ? error.name : typeof error,
      }),
    );
    return Response.json(
      { error: "Unable to verify your current session." },
      { status: 500 },
    );
  }

  const contentLength = Number(request.headers.get("content-length"));
  if (Number.isFinite(contentLength) && contentLength > 16 * 1024) {
    return Response.json(
      { error: "Question requests must be 16 KB or smaller." },
      { status: 413 },
    );
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Request body must be valid JSON." }, { status: 400 });
  }

  const parsed = answerSchema.safeParse(body);
  if (!parsed.success) {
    return Response.json(
      { error: "Provide a question of up to 1,000 characters." },
      { status: 400 },
    );
  }

  const requestId = randomUUID();
  try {
    const embedding = await embedQuery(parsed.data.query);
    const chunks = await searchDocumentChunks({
      userId,
      embedding,
      topK: 5,
    });

    if (chunks.length === 0) {
      return Response.json({ answer: NO_DOCUMENT_ANSWER, citations: [] });
    }

    const { system, sources } = buildDocumentAnswerPrompt(chunks);
    const estimatedInputTokens = countTokens(`${system}\n${parsed.data.query}`);
    const result = streamLlm({
      requestId,
      chatId: requestId,
      estimatedInputTokens,
      system,
      messages: [{ role: "user", content: parsed.data.query }],
      abortSignal: request.signal,
    });
    let generated = "";
    for await (const textDelta of result.textStream) {
      generated += textDelta;
    }
    const mapped = mapAnswerCitations(generated, sources);

    return Response.json(mapped);
  } catch (error) {
    console.error(
      JSON.stringify({
        event: "rag.answer.failed",
        requestId,
        userId,
        errorType: error instanceof Error ? error.name : typeof error,
      }),
    );
    return Response.json(
      { error: "Unable to answer from your documents. Check server logs and retry." },
      { status: 503 },
    );
  }
}
