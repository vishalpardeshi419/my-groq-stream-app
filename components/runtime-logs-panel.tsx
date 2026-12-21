"use client";

import { useEffect, useMemo, useState } from "react";
import { ArrowLeft, RefreshCw, Search, Trash2, X } from "lucide-react";
import type { RuntimeLogEntry } from "@/lib/runtime-logs";
import {
  groupRuntimeLogs,
  type RuntimeLogGroup,
  type RuntimeLogGroupStatus,
} from "@/lib/runtime-log-groups";

type RuntimeLogsPanelProps = {
  isOpen?: boolean;
  onClose?: () => void;
};

function getDisplayStatus(entry: RuntimeLogEntry) {
  const status =
    typeof entry.status === "string" ? entry.status.toLowerCase() : "";

  if (entry.event === "agent.step.completed") return "Agent completed";
  if (
    entry.event === "llm.response.completed" ||
    (entry.event === "chat.message.persisted" &&
      status === "completed" &&
      entry.role === "assistant")
  ) {
    return "Chat completed";
  }
  if (
    entry.event === "llm.request.started" ||
    entry.event.endsWith(".started")
  ) {
    return entry.event.startsWith("agent.") ? "Agent in progress" : "Chat in progress";
  }
  if (typeof entry.status === "string" && entry.status.trim()) {
    return entry.status;
  }
  if (entry.event.endsWith(".completed")) return "Completed";
  if (entry.event.endsWith(".failed")) return "Failed";
  if (entry.event.endsWith(".aborted")) return "Aborted";
  return "—";
}

function getStatusBadgeClass(status: string, embedded: boolean) {
  const normalizedStatus = status.toLowerCase();
  const colors =
    normalizedStatus.includes("completed") ||
    ["success", "completed"].includes(normalizedStatus)
    ? embedded
      ? "bg-emerald-500/15 text-emerald-300"
      : "bg-emerald-100 text-emerald-800"
    : ["error", "failed", "rejected"].some((value) =>
        normalizedStatus.includes(value),
      )
      ? embedded
        ? "bg-red-500/15 text-red-300"
        : "bg-red-100 text-red-800"
      : ["timed out", "abstained"].some((value) =>
          normalizedStatus.includes(value),
        )
        ? embedded
          ? "bg-amber-500/15 text-amber-300"
          : "bg-amber-100 text-amber-800"
      : ["in progress", "aborted"].some((value) =>
          normalizedStatus.includes(value),
        )
        ? embedded
          ? "bg-sky-500/15 text-sky-300"
          : "bg-sky-100 text-sky-800"
      : embedded
        ? "bg-slate-800 text-slate-300"
        : "bg-black/5 text-foreground/75";

  return `rounded-full px-2 py-0.5 font-medium ${colors}`;
}

function formatGroupStatus(status: RuntimeLogGroupStatus) {
  return status === "other" ? "Other events" : status;
}

function formatTimestamp(timestamp: string) {
  const parsed = Date.parse(timestamp);
  return Number.isNaN(parsed) ? "—" : new Date(parsed).toLocaleString();
}

function formatLatency(latencyMs: number | null) {
  if (latencyMs === null) return "—";
  if (latencyMs < 1_000) return `${latencyMs} ms`;
  return `${(latencyMs / 1_000).toFixed(2)} s`;
}

function matchesGroup(
  group: RuntimeLogGroup,
  eventFilter: string,
  normalizedSearch: string,
) {
  return group.events.some((entry) => {
    if (eventFilter !== "all" && entry.event !== eventFilter) return false;
    if (!normalizedSearch) return true;
    return (
      group.question.toLowerCase().includes(normalizedSearch) ||
      JSON.stringify(entry).toLowerCase().includes(normalizedSearch)
    );
  });
}

export function RuntimeLogsPanel({
  isOpen = true,
  onClose,
}: RuntimeLogsPanelProps) {
  const embedded = onClose !== undefined;
  const [logs, setLogs] = useState<RuntimeLogEntry[]>([]);
  const [search, setSearch] = useState("");
  const [eventFilter, setEventFilter] = useState("all");
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [refreshVersion, setRefreshVersion] = useState(0);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expansionOverrides, setExpansionOverrides] = useState<
    Map<string, boolean>
  >(() => new Map());

  useEffect(() => {
    if (!isOpen) return;

    let active = true;

    const refreshLogs = async () => {
      setRefreshing(true);
      try {
        const response = await fetch("/api/logs", { cache: "no-store" });
        if (!response.ok) {
          throw new Error(
            response.status === 404
              ? "Runtime log viewing is available only in development."
              : "Could not load runtime logs.",
          );
        }
        const result: { logs: RuntimeLogEntry[] } = await response.json();
        if (active) {
          setLogs(result.logs);
          setError(null);
        }
      } catch (loadError) {
        if (active) {
          setError(
            loadError instanceof Error
              ? loadError.message
              : "Could not load runtime logs.",
          );
        }
      } finally {
        if (active) setRefreshing(false);
      }
    };

    void refreshLogs();
    const interval = autoRefresh
      ? window.setInterval(() => void refreshLogs(), 3_000)
      : undefined;

    return () => {
      active = false;
      if (interval !== undefined) window.clearInterval(interval);
    };
  }, [autoRefresh, isOpen, refreshVersion]);

  const groups = useMemo(() => groupRuntimeLogs(logs), [logs]);
  const latestGroupId = groups[0]?.id;
  const events = Array.from(new Set(logs.map((entry) => entry.event))).sort();
  const normalizedSearch = search.trim().toLowerCase();
  const filteredGroups = groups.filter((group) =>
    matchesGroup(group, eventFilter, normalizedSearch),
  );
  const filteredEventCount = filteredGroups.reduce(
    (count, group) => count + group.events.length,
    0,
  );

  async function clearLogs() {
    try {
      const response = await fetch("/api/logs", { method: "DELETE" });
      if (!response.ok) throw new Error("Could not clear runtime logs.");
      setLogs([]);
      setError(null);
    } catch (clearError) {
      setError(
        clearError instanceof Error
          ? clearError.message
          : "Could not clear runtime logs.",
      );
    }
  }

  const borderClass = embedded
    ? "border-slate-800"
    : "border-black/10 dark:border-white/15";
  const mutedTextClass = embedded
    ? "text-slate-400"
    : "text-foreground/60";
  const controlClass = embedded
    ? "border-slate-700 bg-slate-950 text-slate-100 focus:border-blue-500"
    : "border-black/15 bg-transparent text-foreground focus:border-emerald-600 dark:border-white/20 dark:focus:border-emerald-400";
  const iconButtonClass = embedded
    ? "border-slate-700 hover:bg-slate-800"
    : "border-black/15 hover:bg-black/5 dark:border-white/20 dark:hover:bg-white/5";
  const clearButtonClass = embedded
    ? "border-red-900/50 text-red-400"
    : "border-red-600/30 text-red-700 dark:border-white/20 dark:text-red-400";
  const errorClass = embedded
    ? "border-red-900/70 bg-red-950/60 text-red-200"
    : "border-red-600/30 bg-red-600/5 text-red-700 dark:text-red-300";
  const PanelContainer = embedded ? "div" : "main";

  return (
    <PanelContainer
      className={
        embedded
          ? "flex h-full min-h-0 flex-col bg-[#0d1119] text-slate-100"
          : "mx-auto flex min-h-screen w-full max-w-6xl flex-col px-4 py-6 text-foreground sm:px-6 lg:px-8"
      }
    >
      <header
        className={`flex shrink-0 items-start justify-between gap-3 border-b pb-4 ${
          embedded ? `border-slate-800 px-4 pt-4` : `pb-5 ${borderClass}`
        }`}
      >
        <div className="min-w-0">
          {!embedded && (
            <a
              href="/ui/root"
              className={`mb-3 inline-flex items-center gap-2 text-sm ${mutedTextClass} hover:text-foreground`}
            >
              <ArrowLeft aria-hidden="true" className="h-4 w-4" />
              Chat
            </a>
          )}
          {embedded ? (
            <h2 className="text-base font-semibold">Runtime logs</h2>
          ) : (
            <h1 className="text-2xl font-semibold">Runtime logs</h1>
          )}
          <p className={`mt-1 text-xs leading-relaxed ${mutedTextClass}`}>
            Development session · latest 500 events · resets on server restart
          </p>
        </div>
        {embedded ? (
          <button
            type="button"
            onClick={onClose}
            aria-label="Close runtime logs"
            title="Close runtime logs"
            className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-slate-700 text-slate-300 transition-colors hover:bg-slate-800 hover:text-white"
          >
            <X aria-hidden="true" className="h-4 w-4" />
          </button>
        ) : (
          <div className="flex shrink-0 items-center gap-2 text-xs text-emerald-700 dark:text-emerald-400">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            In-memory capture
          </div>
        )}
      </header>

      <section
        aria-label="Log controls"
        className={`flex shrink-0 flex-wrap items-center gap-2 border-b py-3 ${
          embedded ? `px-4 ${borderClass}` : `gap-3 py-4 ${borderClass}`
        }`}
      >
        <label className="relative min-w-0 flex-1 basis-full sm:basis-52">
          <Search
            aria-hidden="true"
            className={`pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 ${mutedTextClass}`}
          />
          <input
            type="search"
            value={search}
            onChange={(event) => setSearch(event.currentTarget.value)}
            placeholder="Search events or request IDs"
            aria-label="Search logs"
            className={`h-10 w-full rounded-lg border bg-transparent pl-9 pr-3 text-sm outline-none ${controlClass}`}
          />
        </label>

        <select
          value={eventFilter}
          onChange={(event) => setEventFilter(event.currentTarget.value)}
          aria-label="Filter by event type"
          className={`h-10 min-w-0 flex-1 rounded-lg border px-3 text-sm outline-none sm:min-w-40 ${controlClass}`}
        >
          <option value="all">All event types</option>
          {events.map((event) => (
            <option key={event} value={event}>
              {event}
            </option>
          ))}
        </select>

        <label
          className={`flex h-10 items-center gap-2 px-1 text-xs ${embedded ? "text-slate-300" : "text-foreground/75"}`}
        >
          <input
            type="checkbox"
            checked={autoRefresh}
            onChange={(event) => setAutoRefresh(event.currentTarget.checked)}
            className={embedded ? "accent-blue-500" : "accent-emerald-600"}
          />
          Auto-refresh
        </label>

        <button
          type="button"
          onClick={() => setRefreshVersion((version) => version + 1)}
          aria-label="Refresh logs"
          title="Refresh logs"
          className={`inline-flex h-9 w-9 items-center justify-center rounded-lg border transition-colors ${iconButtonClass}`}
        >
          <RefreshCw
            aria-hidden="true"
            className={`h-4 w-4 ${refreshing ? "animate-spin" : ""}`}
          />
        </button>
        <button
          type="button"
          onClick={clearLogs}
          disabled={logs.length === 0}
          aria-label="Clear logs"
          title="Clear logs"
          className={`inline-flex h-9 w-9 items-center justify-center rounded-lg border transition-colors hover:bg-red-500/10 disabled:cursor-not-allowed disabled:opacity-40 ${clearButtonClass}`}
        >
          <Trash2 aria-hidden="true" className="h-4 w-4" />
        </button>
      </section>

      <div
        className={`flex shrink-0 items-center justify-between gap-2 px-4 py-3 text-xs ${mutedTextClass}`}
      >
        <span>
          {filteredGroups.length} groups · {filteredEventCount} events shown ·{" "}
          {logs.length} retained
        </span>
        <span className="hidden sm:inline">
          Refreshes every 3 seconds
        </span>
      </div>

      {error && (
        <div
          role="alert"
          className={`mx-4 mb-3 rounded-lg border px-3 py-2 text-sm ${errorClass}`}
        >
          {error}
        </div>
      )}

      <section
        aria-label="Log events"
        className={`chat-scroll min-h-0 flex-1 overflow-y-auto px-4 ${
          embedded ? "divide-y divide-slate-800" : "divide-y divide-black/10 dark:divide-white/15"
        }`}
      >
        {filteredGroups.length === 0 ? (
          <div className="py-12 text-center">
            <p className="text-sm font-medium">
              {logs.length ? "No matching events" : "No runtime events yet"}
            </p>
            <p className={`mt-1 text-sm ${mutedTextClass}`}>
              {logs.length
                ? "Try changing the search or event filter."
                : "Events will appear here as the app handles requests."}
            </p>
          </div>
        ) : (
          filteredGroups.map((group) => (
            <details
              key={group.id}
              open={
                expansionOverrides.get(group.id) ??
                group.id === latestGroupId
              }
              onToggle={(event) => {
                const isOpen = event.currentTarget.open;
                setExpansionOverrides((current) => {
                  const next = new Map(current);
                  next.set(group.id, isOpen);
                  return next;
                });
              }}
              className="group py-3"
            >
              <summary className="flex cursor-pointer flex-wrap items-start gap-x-3 gap-y-2 text-xs">
                <span className="min-w-0 flex-1">
                  <span
                    className={`block truncate text-[13px] font-medium ${
                      embedded ? "text-slate-100" : "text-foreground"
                    }`}
                  >
                    {group.question}
                  </span>
                  {group.requestId && (
                    <span
                      className={`mt-1 block truncate font-mono ${mutedTextClass}`}
                    >
                      {group.requestId}
                    </span>
                  )}
                  <span
                    className={`mt-1 block font-mono ${mutedTextClass}`}
                  >
                    {group.events.length} events
                  </span>
                  {group.toolUsage.length > 0 && (
                    <span
                      className={`mt-1 block truncate ${mutedTextClass}`}
                      aria-label="Tools used"
                    >
                      Tools:{" "}
                      {group.toolUsage
                        .map(
                          ({ toolName, callCount, attemptCount }) =>
                            `${toolName} ×${callCount}${
                              attemptCount !== callCount
                                ? attemptCount > 0
                                  ? ` (${attemptCount} attempts)`
                                  : " (not executed)"
                                : ""
                            }`,
                        )
                        .join(" · ")}
                    </span>
                  )}
                </span>
                <span
                  className={`flex max-w-full flex-wrap items-center justify-end gap-x-3 gap-y-1 text-right tabular-nums ${mutedTextClass}`}
                >
                  <time dateTime={group.timestamp}>
                    {formatTimestamp(group.timestamp)}
                  </time>
                  <span
                    className={getStatusBadgeClass(formatGroupStatus(group.status), embedded)}
                  >
                    {formatGroupStatus(group.status)}
                  </span>
                  <span>{formatLatency(group.latencyMs)}</span>
                </span>
              </summary>
              <div className="mt-2 border-l pl-3">
                {group.events.map((entry) => (
                  <details key={entry.id} className="border-t py-2 first:border-t-0">
                    <summary className="flex cursor-pointer flex-wrap items-center gap-x-3 gap-y-1 text-xs">
                      <span className="min-w-0 flex-1 truncate font-mono">
                        {entry.event}
                      </span>
                      <time
                        className={`tabular-nums ${mutedTextClass}`}
                        dateTime={entry.timestamp}
                      >
                        {formatTimestamp(entry.timestamp)}
                      </time>
                      <span
                        className={getStatusBadgeClass(
                          getDisplayStatus(entry),
                          embedded,
                        )}
                      >
                        {getDisplayStatus(entry)}
                      </span>
                      <span className={`tabular-nums ${mutedTextClass}`}>
                        {typeof entry.latencyMs === "number"
                          ? `${entry.latencyMs} ms`
                          : "—"}
                      </span>
                    </summary>
                    <pre
                      className={`chat-scroll mt-2 max-h-96 overflow-auto rounded-lg border p-3 text-xs leading-5 ${
                        embedded
                          ? "border-slate-800 bg-slate-950 text-slate-300"
                          : "border-black/10 bg-black/[.03] text-foreground/80 dark:border-white/15 dark:bg-white/[.04]"
                      }`}
                    >
                      {JSON.stringify(entry, null, 2)}
                    </pre>
                  </details>
                ))}
              </div>
            </details>
          ))
        )}
      </section>
    </PanelContainer>
  );
}
