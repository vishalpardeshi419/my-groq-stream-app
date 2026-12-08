"use client";

import { FormEvent, useState } from "react";
import type { RetrievalTrace } from "@/lib/rag/retrieval-trace";
import { RetrievalTracePanel } from "./retrieval-trace-panel";

type UploadResult = {
  documentId: string;
  sourceFile: string;
  chunkCount: number;
  duplicate: boolean;
  extractedTextPreview: string;
};

type SearchResult = {
  chunk_id: string;
  document_id: string;
  source_file: string;
  page_number: number | null;
  section_title: string | null;
  content: string;
  token_count: number;
  similarity: number;
  hybrid_score: number;
  vector_rank: number | null;
  keyword_rank: number | null;
};

type AnswerCitation = {
  id: number;
  chunkId: string;
  sourceFile: string;
  pageNumber: number | null;
  sectionTitle: string | null;
};

type SubQueryDiagnostic = {
  query: string;
  passedThreshold: boolean;
  candidateCount: number;
  topCandidates: Array<{
    rank: number;
    chunkId: string;
    pageNumber: number | null;
    similarity: number;
    rrfScore: number;
  }>;
};

type AnswerResult = {
  answer: string;
  citations: AnswerCitation[];
  answerPath: "document" | "not-in-document";
  sourceLabel: string;
  queryDiagnostics: {
    cleanedQuestion: string;
    decompositionAttempted: boolean;
    decomposed: boolean;
    fallback: boolean;
    subQueries: string[];
    subQueryResults: SubQueryDiagnostic[];
  };
  retrievalTrace: RetrievalTrace;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object";
}

function isRetrievalTrace(value: unknown): value is RetrievalTrace {
  if (!isRecord(value)) return false;
  const trace = value;
  const query = trace.query;
  const method = trace.method;
  return (
    typeof trace.answerModelCalled === "boolean" &&
    typeof trace.promptContext === "string" &&
    Array.isArray(trace.vectorCandidates) &&
    Array.isArray(trace.keywordCandidates) &&
    Array.isArray(trace.fusedCandidates) &&
    Array.isArray(trace.promptChunks) &&
    isRecord(query) &&
    typeof query.original === "string" &&
    typeof query.search === "string" &&
    typeof query.rewritten === "boolean" &&
    isRecord(method) &&
    typeof method.vectorRanking === "string" &&
    typeof method.keywordRanking === "string" &&
    typeof method.fusion === "string" &&
    typeof method.rrfConstant === "number" &&
    typeof method.rerankingEnabled === "boolean"
  );
}

async function readJson(response: Response) {
  return (await response.json()) as Record<string, unknown>;
}

export function DocumentWorkspace() {
  const [file, setFile] = useState<File | null>(null);
  const [uploadResult, setUploadResult] = useState<UploadResult | null>(null);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SearchResult[]>([]);
  const [answerQuery, setAnswerQuery] = useState("");
  const [answerResult, setAnswerResult] = useState<AnswerResult | null>(null);
  const [answerErrorTrace, setAnswerErrorTrace] = useState<RetrievalTrace | null>(null);
  const [answerErrorRequestId, setAnswerErrorRequestId] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [answerError, setAnswerError] = useState("");
  const [status, setStatus] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const [isSearching, setIsSearching] = useState(false);
  const [isAnswering, setIsAnswering] = useState(false);

  async function uploadDocument(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file) return;

    setError("");
    setStatus("");
    setIsUploading(true);
    try {
      const formData = new FormData();
      formData.set("file", file);
      const response = await fetch("/api/documents", {
        method: "POST",
        body: formData,
      });
      const body = await readJson(response);
      if (!response.ok) {
        throw new Error(
          typeof body.error === "string"
            ? body.error
            : "Unable to index this document.",
        );
      }
      const indexed = body as UploadResult;
      setUploadResult(indexed);
      setStatus(
        indexed.duplicate
          ? "This file was already indexed for your account."
          : `Indexed ${indexed.chunkCount} chunks from ${indexed.sourceFile}.`,
      );
    } catch (uploadError) {
      setError(
        uploadError instanceof Error
          ? uploadError.message
          : "Unable to upload this document.",
      );
    } finally {
      setIsUploading(false);
    }
  }

  async function searchDocuments(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setStatus("");
    setIsSearching(true);
    try {
      const response = await fetch("/api/documents/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, topK: 5 }),
      });
      const body = await readJson(response);
      if (!response.ok) {
        throw new Error(
          typeof body.error === "string"
            ? body.error
            : "Unable to search your documents.",
        );
      }
      const found = body.results as SearchResult[];
      setResults(found);
      setStatus(
        found.length === 0
          ? "No chunks found yet. Upload a document, then try another query."
          : `Found ${found.length} matching chunks.`,
      );
    } catch (searchError) {
      setError(
        searchError instanceof Error
          ? searchError.message
          : "Unable to search your documents.",
      );
    } finally {
      setIsSearching(false);
    }
  }

  async function askDocuments(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setAnswerError("");
    setAnswerErrorTrace(null);
    setAnswerErrorRequestId(null);
    setAnswerResult(null);
    setIsAnswering(true);
    try {
      const response = await fetch("/api/documents/answer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: answerQuery }),
      });
      const body = await readJson(response);
      if (!response.ok) {
        if (typeof body.requestId === "string") {
          setAnswerErrorRequestId(body.requestId);
        }
        if (isRetrievalTrace(body.retrievalTrace)) {
          setAnswerErrorTrace(body.retrievalTrace);
        }
        throw new Error(
          typeof body.error === "string"
            ? body.error
            : "Unable to answer from your documents.",
        );
      }
      setAnswerResult(body as AnswerResult);
    } catch (askError) {
      setAnswerError(
        askError instanceof Error
          ? askError.message
          : "Unable to answer from your documents.",
      );
    } finally {
      setIsAnswering(false);
    }
  }

  return (
    <div className="space-y-6">
      <section className="space-y-4 rounded-lg border border-zinc-200 p-5 dark:border-zinc-800">
        <h2 className="text-lg font-medium">Index a document</h2>
        <p className="text-sm text-zinc-600 dark:text-zinc-400">
          PDF, DOCX, Markdown, or TXT; maximum 10 MB. Scanned PDFs use local Tesseract OCR.
        </p>
        <form onSubmit={uploadDocument} className="flex flex-col gap-3 sm:flex-row">
          <input
            aria-label="Document file"
            type="file"
            accept=".pdf,.docx,.md,.markdown,.txt"
            onChange={(event) => {
              setFile(event.currentTarget.files?.[0] ?? null);
              setUploadResult(null);
            }}
            className="min-w-0 flex-1 text-sm"
          />
          <button
            type="submit"
            disabled={!file || isUploading}
            className="rounded bg-blue-600 px-4 py-2 text-sm text-white disabled:opacity-50"
          >
            {isUploading ? "Indexing…" : "Upload and index"}
          </button>
        </form>
        {uploadResult && (
          <details className="rounded bg-zinc-50 p-3 text-sm dark:bg-zinc-900">
            <summary className="cursor-pointer font-medium">
              Inspect extracted text preview
            </summary>
            <pre className="mt-3 max-h-72 overflow-auto whitespace-pre-wrap text-xs">
              {uploadResult.extractedTextPreview}
            </pre>
          </details>
        )}
      </section>

      <section className="space-y-4 rounded-lg border border-zinc-200 p-5 dark:border-zinc-800">
        <h2 className="text-lg font-medium">Ask your documents</h2>
        <p className="text-sm text-zinc-600 dark:text-zinc-400">
          Answers use your indexed documents only and include citations to the
          source file and page when available.
        </p>
        <form onSubmit={askDocuments} className="flex gap-2">
          <input
            aria-label="Question about your documents"
            value={answerQuery}
            onChange={(event) => setAnswerQuery(event.currentTarget.value)}
            maxLength={1_000}
            placeholder="Ask a question answered by your documents"
            className="min-w-0 flex-1 rounded border border-zinc-300 bg-transparent px-3 py-2 text-sm dark:border-zinc-700"
          />
          <button
            type="submit"
            disabled={!answerQuery.trim() || isAnswering}
            className="rounded bg-blue-600 px-4 py-2 text-sm text-white disabled:opacity-50"
          >
            {isAnswering ? "Answering…" : "Ask"}
          </button>
        </form>
        {answerResult && (
          <div className="space-y-3 rounded bg-zinc-50 p-4 dark:bg-zinc-900">
            <p className="whitespace-pre-wrap text-sm">{answerResult.answer}</p>
            <p className="border-t border-zinc-200 pt-2 text-xs text-zinc-600 dark:border-zinc-800 dark:text-zinc-400">
              Source: {answerResult.sourceLabel}
            </p>
            {answerResult.citations.length > 0 && (
              <div className="space-y-1 border-t border-zinc-200 pt-3 dark:border-zinc-800">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-zinc-600 dark:text-zinc-400">
                  Sources
                </h3>
                <ul className="list-none space-y-1 text-sm">
                  {answerResult.citations.map((citation) => (
                    <li key={citation.id}>
                      <span className="font-medium">[{citation.id}]</span>{" "}
                      {citation.sourceFile}
                      {citation.pageNumber != null &&
                        ` · Page ${citation.pageNumber}`}
                      {citation.sectionTitle && ` · ${citation.sectionTitle}`}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {answerResult.queryDiagnostics.subQueryResults.length > 0 && (
              <details className="border-t border-zinc-200 pt-2 text-xs dark:border-zinc-800">
                <summary className="cursor-pointer font-medium">
                  Query decomposition and relevance
                </summary>
                <ol className="mt-2 space-y-2">
                  {answerResult.queryDiagnostics.subQueryResults.map(
                    (diagnostic, queryIndex) => (
                      <li key={`${queryIndex}-${diagnostic.query}`}>
                        <p>
                          {diagnostic.passedThreshold
                            ? "Covered"
                            : "Not covered"}{" "}
                          · {diagnostic.query}
                        </p>
                        <ol className="ml-4 list-decimal">
                          {diagnostic.topCandidates.map((candidate) => (
                            <li key={candidate.chunkId}>
                              #{candidate.rank} · Page{" "}
                              {candidate.pageNumber ?? "unknown"} · similarity{" "}
                              {candidate.similarity.toFixed(3)} · RRF{" "}
                              {candidate.rrfScore.toFixed(6)}
                            </li>
                          ))}
                        </ol>
                      </li>
                    ),
                  )}
                </ol>
              </details>
            )}
            <RetrievalTracePanel trace={answerResult.retrievalTrace} />
          </div>
        )}
        {answerError && (
          <>
            <p role="alert" className="text-sm text-red-600">
              {answerError}
            </p>
            {answerErrorRequestId && (
              <p className="text-xs text-zinc-500">
                Request ID: {answerErrorRequestId}
              </p>
            )}
            {answerErrorTrace && (
              <RetrievalTracePanel trace={answerErrorTrace} />
            )}
          </>
        )}
      </section>

      <section className="space-y-4 rounded-lg border border-zinc-200 p-5 dark:border-zinc-800">
        <h2 className="text-lg font-medium">Search indexed chunks</h2>
        <form onSubmit={searchDocuments} className="flex gap-2">
          <input
            aria-label="Search query"
            value={query}
            onChange={(event) => setQuery(event.currentTarget.value)}
            maxLength={1_000}
            placeholder="Try: refund policy"
            className="min-w-0 flex-1 rounded border border-zinc-300 bg-transparent px-3 py-2 text-sm dark:border-zinc-700"
          />
          <button
            type="submit"
            disabled={!query.trim() || isSearching}
            className="rounded bg-zinc-900 px-4 py-2 text-sm text-white disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-900"
          >
            {isSearching ? "Searching…" : "Search"}
          </button>
        </form>
        {results.length > 0 && (
          <ol className="space-y-3">
            {results.map((result) => (
              <li
                key={result.chunk_id}
                className="space-y-2 rounded bg-zinc-50 p-4 dark:bg-zinc-900"
              >
                <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-zinc-600 dark:text-zinc-400">
                  <span>{result.source_file}</span>
                  {result.page_number != null && (
                    <span>Page {result.page_number}</span>
                  )}
                  {result.section_title && <span>{result.section_title}</span>}
                  <span>RRF {result.hybrid_score.toFixed(4)}</span>
                  {result.vector_rank != null && (
                    <span>Vector rank {result.vector_rank}</span>
                  )}
                  {result.keyword_rank != null && (
                    <span>Keyword rank {result.keyword_rank}</span>
                  )}
                  <span>Cosine similarity {result.similarity.toFixed(3)}</span>
                </div>
                <p className="whitespace-pre-wrap text-sm">{result.content}</p>
              </li>
            ))}
          </ol>
        )}
      </section>

      {(error || status) && (
        <p
          role={error ? "alert" : "status"}
          className={
            error
              ? "text-sm text-red-600"
              : "text-sm text-emerald-700 dark:text-emerald-400"
          }
        >
          {error || status}
        </p>
      )}
    </div>
  );
}
