import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { McpServer } from "@modelcontextprotocol/server";
import { serveStdio } from "@modelcontextprotocol/server/stdio";
import { getDatabasePool } from "../../lib/database";
import { registerSearchDocsTool } from "./tool";

function getConfiguredUserId() {
  const userId = process.env.MCP_SEARCH_DOCS_USER_ID?.trim();
  if (!userId) {
    throw new Error(
      "Set MCP_SEARCH_DOCS_USER_ID to the database user ID whose documents this server may search.",
    );
  }
  return userId;
}

export function startSearchDocsServer() {
  // The app's retrieval logger uses console.info; stdout is reserved for MCP frames.
  console.info = (...args: unknown[]) => console.error(...args);

  const userId = getConfiguredUserId();
  const handle = serveStdio(() => {
    const server = new McpServer({
      name: "search-docs",
      version: "1.0.0",
    });
    registerSearchDocsTool(server, userId);
    server.server.onclose = () => {
      void getDatabasePool()
        .end()
        .catch((error: unknown) =>
          console.error("Could not close the document search database pool.", error),
        );
    };
    return server;
  });

  process.once("SIGINT", () => void handle.close());
  process.once("SIGTERM", () => void handle.close());
  return handle;
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(resolve(process.argv[1])).href
) {
  try {
    startSearchDocsServer();
  } catch (error) {
    console.error("Could not start the search-docs MCP server.", error);
    process.exitCode = 1;
  }
}
