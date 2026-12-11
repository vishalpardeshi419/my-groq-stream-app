# Day 19: Agent orchestration decision

## Result

The separate LangGraph prototype is in `experiments/langgraph/agent.ts`. It has an LLM node, a one-call-at-a-time tool node, conditional edges back to the model or to `END`, per-step context preflight, and a checkpointed approval interrupt. It reuses `streamLlm`, existing tool schemas/executors, risk classification, and structured logging. The production route and tool definitions were not changed.

The deterministic Day 18 matrix passed **10/10 scenarios** for the existing tool-definition baseline and **10/10** for the graph: document search, record read, mocked weather, multiple calls, invalid arguments, tool failure, approval, rejection, edited approval arguments, and pause/resume. Provider and weather API calls were mocked. The baseline uses scripted calls against the production tool definitions; this is not a live-provider or full HTTP-route A/B test.

## Comparison

| Dimension | Existing AI SDK route | LangGraph experiment |
|---|---|---|
| Lines of code | About 539 lines in the route orchestration span (route lines 732–1270); tools are shared separately. | 461 lines for the standalone graph adapter; shares the same tool definitions. |
| Resumability | Application-level approval/session state is persisted by the existing chat workflow. | `MemorySaver` checkpoints approval state in-process; restarting the process loses it. |
| Streaming | Integrated into the existing Next.js UI message stream and persistence lifecycle. | `streamLlm` deltas are exposed through a callback; UI protocol/persistence integration remains to be done. |
| Debuggability | Existing request, token, tool, and persistence events are comprehensive. | Adds explicit node, step, tool, and approval events; provider logs are reused. |
| Branching | Existing `prepareStep`/stop conditions and route branches are imperative. | Conditional graph edges make branching and pause/resume transitions explicit. |
| Dependency weight | No LangGraph dependency. | Adds `@langchain/langgraph` (4.66 MB unpacked); npm reported 18 packages added. |

## Recommendation

Keep the current route for production: it already owns streaming, persistence, cancellation, and durable approvals. Choose LangGraph when the workflow develops substantially more conditional branches or needs explicit graph state; before production use, replace `MemorySaver` with a durable checkpointer and integrate its stream and state lifecycle with the chat API. This evaluation does not establish a performance advantage or verify live Groq behavior.
