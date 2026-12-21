"use client";

import type { RetrievalTrace, RetrievalTraceCandidate } from "@/lib/rag/retrieval-trace";

function CandidateList({
  title,
  candidates,
  scoreLabel,
}: {
  title: string;
  candidates: RetrievalTraceCandidate[];
  scoreLabel: "similarity" | "keywordScore" | "rrfScore";
}) {
  const scoreName = {
    similarity: "Cosine similarity",
    keywordScore: "ts_rank_cd",
    rrfScore: "RRF score",
  }[scoreLabel];

  return (
    <details className="rounded-lg border border-slate-600 p-3">
      <summary className="cursor-pointer font-medium">
        {title} ({candidates.length})
      </summary>
      {candidates.length === 0 ? (
        <p className="mt-2 text-slate-400">No candidates at this stage.</p>
      ) : (
        <ol className="mt-2 space-y-2">
          {candidates.map((candidate) => {
            const score = candidate[scoreLabel];
            return (
              <li
                key={`${candidate.rank}-${candidate.chunkId}`}
                className="rounded-lg bg-slate-950/70 p-2"
              >
                <p className="font-medium">
                  #{candidate.rank} · {candidate.sourceFile}
                  {candidate.pageNumber != null &&
                    ` · Page ${candidate.pageNumber}`}
                  {candidate.sectionTitle && ` · ${candidate.sectionTitle}`}
                </p>
                <p className="mt-1 text-slate-400">
                  {scoreName}: {score?.toFixed(6) ?? "N/A"}
                  {scoreLabel === "rrfScore" &&
                    ` · Vector rank: ${candidate.vectorRank ?? "—"} · Keyword rank: ${candidate.keywordRank ?? "—"}`}
                  {scoreLabel === "keywordScore" &&
                    ` · Vector similarity: ${candidate.similarity.toFixed(6)}`}
                </p>
              </li>
            );
          })}
        </ol>
      )}
    </details>
  );
}

export function RetrievalTracePanel({ trace }: { trace: RetrievalTrace }) {
  return (
    <details className="mt-3 rounded-lg border border-slate-600 p-3 text-xs">
      <summary className="cursor-pointer font-semibold">
        How retrieval selected this answer
      </summary>
      <div className="mt-3 space-y-3">
        <dl className="space-y-1">
          <div>
            <dt className="inline font-semibold">Question: </dt>
            <dd className="inline break-words">{trace.query.original}</dd>
          </div>
          <div>
            <dt className="inline font-semibold">Search query: </dt>
            <dd className="inline break-words">
              {trace.query.search}
              {trace.query.rewritten ? " (rewritten)" : " (original)"}
            </dd>
          </div>
          <div>
            <dt className="inline font-semibold">Retrieval: </dt>
            <dd className="inline">
              {trace.method.vectorRanking} + {trace.method.keywordRanking},
              {" "}{trace.method.fusion} (k={trace.method.rrfConstant})
              {trace.method.rerankingEnabled ? ", followed by reranking" : ""}
            </dd>
          </div>
        </dl>

        <CandidateList
          title="Vector candidates"
          candidates={trace.vectorCandidates}
          scoreLabel="similarity"
        />
        <CandidateList
          title="PostgreSQL full-text candidates"
          candidates={trace.keywordCandidates}
          scoreLabel="keywordScore"
        />
        <CandidateList
          title="Fused candidates"
          candidates={trace.fusedCandidates}
          scoreLabel="rrfScore"
        />

        <details className="rounded-lg border border-slate-600 p-3">
          <summary className="cursor-pointer font-medium">
            {trace.answerModelCalled
              ? `Exact document context sent to the answer model (${trace.promptChunks.length} chunks)`
              : "Document context not sent (no chunks; model not called)"}
          </summary>
          <p className="mt-2 text-slate-400">
            {trace.answerModelCalled
              ? "This is the exact document context block inside the system prompt, not the complete system prompt."
              : "No matching document chunks were retrieved, so the endpoint returned its fixed abstention without calling the model."}
          </p>
          {trace.answerModelCalled && (
            <pre className="chat-scroll mt-2 max-h-96 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-950 p-3 font-sans">
              {trace.promptContext || "No document context was retrieved."}
            </pre>
          )}
          {trace.promptChunks.length > 0 && (
            <ol className="mt-2 space-y-1">
              {trace.promptChunks.map((source) => (
                <li key={`${source.label}-${source.chunkId}`}>
                  <span className="font-semibold">{source.label}</span>{" "}
                  {source.sourceFile}
                  {source.pageNumber != null &&
                    ` · Page ${source.pageNumber}`}
                  {source.sectionTitle && ` · ${source.sectionTitle}`}
                </li>
              ))}
            </ol>
          )}
        </details>
      </div>
    </details>
  );
}
