import { z } from "zod";
import { auth } from "@/lib/auth";
import { getDatabasePool } from "@/lib/database";

const querySchema = z.object({
  traceId: z.string().uuid().optional(),
  offset: z.coerce.number().int().min(0).max(100_000).default(0),
  sort: z.enum(["recent", "slowest", "expensive"]).default("recent"),
});

export async function GET(request: Request) {
  let userId: string;
  try {
    const session = await auth.api.getSession({ headers: request.headers });
    if (!session?.user.id) {
      return Response.json({ error: "Sign in to view traces." }, { status: 401 });
    }
    userId = session.user.id;
  } catch (error) {
    console.error(JSON.stringify({
      event: "trace.authentication.failed",
      errorType: error instanceof Error ? error.name : typeof error,
    }));
    return Response.json({ error: "Unable to verify your session." }, { status: 500 });
  }

  const params = new URL(request.url).searchParams;
  const parsed = querySchema.safeParse({
    traceId: params.get("traceId") ?? undefined,
    offset: params.get("offset") ?? undefined,
    sort: params.get("sort") ?? undefined,
  });
  if (!parsed.success) {
    return Response.json({ error: "Invalid trace query." }, { status: 400 });
  }
  try {
    const pool = getDatabasePool();
    if (parsed.data.traceId) {
      const { rows } = await pool.query(
        `SELECT request_id, started_at, finished_at, question, intent,
                answer_path, sub_queries, chunks, tool_calls,
                input_tokens, output_tokens, total_latency_ms,
                planning_latency_ms, retrieval_latency_ms, model_latency_ms,
                outcome, estimated_cost_usd,
                planning_model_ms, retrieval_model_ms, answer_model_ms,
                embedding_ms, vector_search_ms, keyword_search_ms, rrf_ms,
                reranking_ms, time_to_first_token_ms, answer_stream_ms,
                stage_metrics
         FROM request_traces WHERE request_id = $1 AND user_id = $2`,
        [parsed.data.traceId, userId],
      );
      if (!rows[0]) {
        return Response.json({ error: "Trace not found." }, { status: 404 });
      }
      return Response.json({ trace: rows[0] }, { headers: { "Cache-Control": "no-store" } });
    }
    const sort = {
      recent: "started_at DESC",
      slowest: "total_latency_ms DESC, started_at DESC",
      expensive: "estimated_cost_usd DESC NULLS LAST, started_at DESC",
    }[parsed.data.sort];
    const [traces, summary] = await Promise.all([
      pool.query(
        `SELECT request_id, started_at, question, intent, answer_path,
                input_tokens, output_tokens, total_latency_ms, outcome,
                estimated_cost_usd
         FROM request_traces WHERE user_id = $1
         ORDER BY ${sort} LIMIT 50 OFFSET $2`,
        [userId, parsed.data.offset],
      ),
      pool.query(
        `SELECT count(*)::int AS total,
                count(*) FILTER (WHERE outcome IN ('partial','service-error','rate-limited','timed-out'))::int AS errors,
                count(*) FILTER (WHERE outcome = 'not-covered')::int AS not_covered,
                percentile_cont(0.5) WITHIN GROUP (ORDER BY total_latency_ms) AS p50_ms,
                percentile_cont(0.95) WITHIN GROUP (ORDER BY total_latency_ms) AS p95_ms,
                sum(estimated_cost_usd) AS known_cost_usd,
                count(*) FILTER (WHERE estimated_cost_usd IS NULL)::int AS unknown_costs
         FROM request_traces WHERE user_id = $1`,
        [userId],
      ),
    ]);
    return Response.json(
      { traces: traces.rows, summary: summary.rows[0], hasMore: traces.rows.length === 50 },
      { headers: { "Cache-Control": "no-store" } },
    );
  } catch (error) {
    console.error(JSON.stringify({
      event: "trace.read.failed",
      errorType: error instanceof Error ? error.name : typeof error,
      errorCode:
        error && typeof error === "object" && "code" in error
          ? String(error.code)
          : undefined,
      errorMessage: error instanceof Error
        ? error.message.slice(0, 512)
        : undefined,
    }));
    return Response.json({ error: "Unable to load traces." }, { status: 500 });
  }
}

export async function DELETE(request: Request) {
  try {
    const session = await auth.api.getSession({ headers: request.headers });
    if (!session?.user.id) {
      return Response.json({ error: "Sign in to clear traces." }, { status: 401 });
    }
    const result = await getDatabasePool().query(
      "DELETE FROM request_traces WHERE user_id = $1",
      [session.user.id],
    );
    return Response.json(
      { cleared: result.rowCount ?? 0 },
      { headers: { "Cache-Control": "no-store" } },
    );
  } catch (error) {
    console.error(JSON.stringify({
      event: "trace.clear.failed",
      errorType: error instanceof Error ? error.name : typeof error,
    }));
    return Response.json({ error: "Unable to clear traces." }, { status: 500 });
  }
}
