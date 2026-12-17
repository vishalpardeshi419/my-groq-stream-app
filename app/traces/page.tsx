"use client";

import { useEffect, useState } from "react";
type Trace = {
  request_id: string;
  started_at: string;
  finished_at?: string;
  question: string;
  intent?: string | null;
  answer_path?: string | null;
  outcome: string;
  total_latency_ms: number;
  planning_latency_ms?: number | null;
  retrieval_latency_ms?: number | null;
  model_latency_ms?: number | null;
  planning_model_ms?: number | null;
  retrieval_model_ms?: number | null;
  answer_model_ms?: number | null;
  embedding_ms?: number | null;
  vector_search_ms?: number | null;
  keyword_search_ms?: number | null;
  rrf_ms?: number | null;
  reranking_ms?: number | null;
  time_to_first_token_ms?: number | null;
  answer_stream_ms?: number | null;
  stage_metrics?: Record<string, { state: "measured" | "skipped" | "unknown"; ms: number | null }>;
  sub_queries?: string[];
  chunks?: Array<{ chunkId: string; pageNumber: number | null; score: number | null }>;
  tool_calls?: Array<{ name: string; durationMs: number | null }>;
  input_tokens: number | null;
  output_tokens: number | null;
  estimated_cost_usd: number | string | null;
};

type Summary = {
  total: number;
  errors: number;
  not_covered: number;
  p50_ms: number | string | null;
  p95_ms: number | string | null;
  known_cost_usd: number | string | null;
  unknown_costs: number;
};

type TraceList = { traces: Trace[]; summary: Summary; hasMore: boolean };
type Sort = "recent" | "slowest" | "expensive";

function cost(value: number | string | null) {
  if (value === null || value === "") return "Unavailable";
  const parsed = typeof value === "number" ? value : Number(value);
  return Number.isFinite(parsed) ? `$${parsed.toFixed(6)}` : "Unavailable";
}

function latency(value: number | string | null) {
  if (value === null || value === "") return "Unavailable";
  const parsed = typeof value === "number" ? value : Number(value);
  return Number.isFinite(parsed) ? `${Math.round(parsed)} ms` : "Unavailable";
}

export default function TracesPage() {
  const [sort, setSort] = useState<Sort>("recent");
  const [offset, setOffset] = useState(0);
  const [version, setVersion] = useState(0);
  const [list, setList] = useState<TraceList | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selected, setSelected] = useState<Trace | null>(null);
  const [error, setError] = useState("");
  const [clearing, setClearing] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    fetch(`/api/traces?sort=${sort}&offset=${offset}`, {
      cache: "no-store",
      signal: controller.signal,
    })
      .then(async (response) => {
        if (!response.ok) {
          throw new Error(response.status === 401
            ? "Sign in to view traces."
            : "Unable to load traces.");
        }
        return await response.json() as TraceList;
      })
      .then((data) => {
        setList(data);
        setError("");
        if (!selectedId && data.traces.length > 0) {
          setSelectedId(data.traces[0].request_id);
        }
      })
      .catch((failure: unknown) => {
        if (controller.signal.aborted) return;
        setList(null);
        setError(failure instanceof Error ? failure.message : "Unable to load traces.");
      });
    return () => controller.abort();
  }, [sort, offset, version, selectedId]);

  useEffect(() => {
    if (!selectedId) return;
    const controller = new AbortController();
    fetch(`/api/traces?traceId=${encodeURIComponent(selectedId)}`, {
      cache: "no-store",
      signal: controller.signal,
    })
      .then(async (response) => {
        if (!response.ok) throw new Error("Unable to load the selected trace.");
        return await response.json() as { trace: Trace };
      })
      .then(({ trace }) => {
        setSelected(trace);
        setError("");
      })
      .catch((failure: unknown) => {
        if (controller.signal.aborted) return;
        setSelected(null);
        setError(failure instanceof Error ? failure.message : "Unable to load the selected trace.");
      });
    return () => controller.abort();
  }, [selectedId]);

  const summary = list?.summary;

  async function clearTraces() {
    if (clearing) return;
    if (!window.confirm("Clear all of your saved request traces?")) return;
    setClearing(true);
    try {
      const response = await fetch("/api/traces", { method: "DELETE" });
      if (!response.ok) {
        throw new Error(
          response.status === 401
            ? "Sign in to clear traces."
            : "Unable to clear traces.",
        );
      }
      setSelectedId(null);
      setSelected(null);
      setOffset(0);
      setError("");
      setVersion((value) => value + 1);
    } catch (clearError) {
      setError(
        clearError instanceof Error
          ? clearError.message
          : "Unable to clear traces.",
      );
    } finally {
      setClearing(false);
    }
  }

  return (
    <main className="mx-auto max-w-6xl space-y-5 p-6 text-sm">
      <header className="space-y-2">
        <a href="/ui/root" className="text-blue-500 underline">Back to chat</a>
        <h1 className="text-2xl font-semibold">Request traces</h1>
        <p>Only your traces are shown. Expired traces are removed on trace activity.</p>
        <p>Content capture is opt-in. Cost is an estimate based on configured rates.</p>
      </header>
      {error && <p role="alert" className="text-red-600">{error}</p>}
      {summary && (
        <section aria-label="Trace summary" className="grid gap-3 sm:grid-cols-4">
          <div>Requests: {summary.total}</div>
          <div>Error rate: {summary.total ? `${(100 * summary.errors / summary.total).toFixed(1)}%` : "0.0%"}</div>
          <div>Not-covered rate: {summary.total ? `${(100 * summary.not_covered / summary.total).toFixed(1)}%` : "0.0%"}</div>
          <div>p50 latency: {latency(summary.p50_ms)}</div>
          <div>p95 latency: {latency(summary.p95_ms)}</div>
          <div className="sm:col-span-4">
            Known estimated cost: {cost(summary.known_cost_usd)} ({summary.unknown_costs} requests have unavailable cost)
          </div>
        </section>
      )}
      <div className="flex flex-wrap gap-3">
        <label>
          Sort by{" "}
          <select
            value={sort}
            onChange={(event) => {
              const value = event.currentTarget.value;
              if (value === "recent" || value === "slowest" || value === "expensive") {
                setSort(value);
                setOffset(0);
                setSelectedId(null);
                setSelected(null);
              }
            }}
            className="border p-2"
          >
            <option value="recent">Most recent</option>
            <option value="slowest">Slowest</option>
            <option value="expensive">Most expensive</option>
          </select>
        </label>
        <button type="button" className="border px-3" onClick={() => setVersion((value) => value + 1)}>
          Refresh
        </button>
        <button
          type="button"
          className="border border-red-300 px-3 text-red-700 disabled:opacity-50"
          onClick={() => void clearTraces()}
          disabled={clearing || !list?.traces.length}
        >
          {clearing ? "Clearing…" : "Clear traces"}
        </button>
      </div>
      <div className="grid items-start gap-5 lg:grid-cols-[minmax(18rem,0.9fr)_minmax(26rem,1.1fr)]">
        <section aria-label="Requests" className="space-y-2 lg:max-h-[calc(100vh-18rem)] lg:overflow-y-auto lg:pr-2">
          {list?.traces.length === 0 && <p>No traces yet.</p>}
          {list?.traces.map((trace) => {
            const isSelected = trace.request_id === selectedId;
            return (
              <button
                key={trace.request_id}
                type="button"
                aria-current={isSelected ? "true" : undefined}
                className={`block w-full rounded border p-3 text-left transition-colors hover:bg-black/5 dark:hover:bg-white/5 ${
                  isSelected
                    ? "border-blue-500 bg-blue-500/10"
                    : "border-black/20 dark:border-white/20"
                }`}
                onClick={() => {
                  setSelected(null);
                  setSelectedId(trace.request_id);
                }}
              >
                <span className="block font-medium">{trace.question}</span>
                <span className="mt-1 block break-all font-mono text-xs opacity-60">{trace.request_id}</span>
                <span className="mt-1 block">
                  {new Date(trace.started_at).toLocaleString()} · {trace.outcome} · {latency(trace.total_latency_ms)} · {trace.input_tokens ?? "?"}/{trace.output_tokens ?? "?"} tokens · {cost(trace.estimated_cost_usd)}
                </span>
              </button>
            );
          })}
          <div className="flex gap-3 pt-1">
            <button type="button" className="border px-3 py-1" disabled={offset === 0} onClick={() => {
              setSelectedId(null);
              setSelected(null);
              setOffset(Math.max(0, offset - 50));
            }}>Previous</button>
            <button type="button" className="border px-3 py-1" disabled={!list?.hasMore} onClick={() => {
              setSelectedId(null);
              setSelected(null);
              setOffset(offset + 50);
            }}>Next</button>
          </div>
        </section>
        {selected ? (
          <section aria-label="Trace details" className="space-y-3 rounded-lg border border-black/20 p-4 dark:border-white/20 lg:sticky lg:top-5">
            <h2 className="break-all text-lg font-semibold">Trace {selected.request_id}</h2>
            <p>Outcome: {selected.outcome} · Intent: {selected.intent ?? "unknown"} · Answer path: {selected.answer_path ?? "unknown"}</p>
            <p>Planning: {latency(selected.planning_latency_ms ?? null)} · Retrieval: {latency(selected.retrieval_latency_ms ?? null)} · Model: {latency(selected.model_latency_ms ?? null)}</p>
            <p>
              Planning model: {latency(selected.planning_model_ms ?? null)} ·
              Retrieval model: {latency(selected.retrieval_model_ms ?? null)} ·
              Answer model: {latency(selected.answer_model_ms ?? null)}
            </p>
            <p>
              Embedding: {latency(selected.embedding_ms ?? null)} ·
              Vector: {latency(selected.vector_search_ms ?? null)} ·
              Keyword: {latency(selected.keyword_search_ms ?? null)} ·
              RRF: {latency(selected.rrf_ms ?? null)} ·
              Reranking: {latency(selected.reranking_ms ?? null)}
            </p>
            <p>
              Time to first token: {latency(selected.time_to_first_token_ms ?? null)} ·
              Answer stream: {latency(selected.answer_stream_ms ?? null)}
            </p>
            {selected.stage_metrics && (
              <p>
                Stage states: {Object.entries(selected.stage_metrics).map(([name, measurement]) =>
                  `${name}=${measurement.state}${measurement.ms === null ? "" : `(${measurement.ms} ms)`}`,
                ).join(" · ")}
              </p>
            )}
            <h3 className="font-semibold">Sub-queries</h3>
            <ul className="list-disc pl-5">{selected.sub_queries?.map((query) => <li key={query}>{query}</li>) ?? <li>None</li>}</ul>
            <h3 className="font-semibold">Chunks</h3>
            {selected.chunks?.length ? (
              <ul className="space-y-1">{selected.chunks.map((chunk) => (
                <li key={chunk.chunkId} className="break-all font-mono text-xs">
                  {chunk.chunkId} · page {chunk.pageNumber ?? "unknown"} · score {chunk.score === null ? "unknown" : chunk.score.toFixed(6)}
                </li>
              ))}</ul>
            ) : <p>None</p>}
            <h3 className="font-semibold">Tool calls</h3>
            {selected.tool_calls?.length ? (
              <ul className="list-disc pl-5">{selected.tool_calls.map((tool) => (
                <li key={tool.name}>{tool.name} · {tool.durationMs === null ? "duration unavailable" : `${tool.durationMs} ms`}</li>
              ))}</ul>
            ) : <p>None</p>}
          </section>
        ) : (
          <section aria-label="Trace details" className="rounded-lg border border-black/20 p-4 text-sm opacity-70 dark:border-white/20">
            Select a request to view details.
          </section>
        )}
      </div>
    </main>
  );
}
