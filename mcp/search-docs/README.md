# search_docs MCP server

This local MCP server exposes one read-only tool, `search_docs`, backed by the app's hybrid document retriever. The configured user ID scopes results to one user's documents. It requires `MCP_SEARCH_DOCS_USER_ID`, `DATABASE_URL`, and `GEMINI_API_KEY and GROQ_API_KEY` in the process environment.

Install the isolated MCP dependencies from the repository root:

```bash
npm install --prefix mcp/search-docs
```

## MCP Inspector

Run this from the repository root after setting the three environment variables above:

```bash
npx @modelcontextprotocol/inspector \
  ./mcp/search-docs/node_modules/.bin/tsx \
  --tsconfig ./mcp/search-docs/tsconfig.json \
  ./mcp/search-docs/server.ts

  npx --no-install @modelcontextprotocol/inspector \
  -e "MCP_SEARCH_DOCS_USER_ID=$MCP_SEARCH_DOCS_USER_ID" \
  -e "DATABASE_URL=$DATABASE_URL" \
  -e "GEMINI_API_KEY=$GEMINI_API_KEY" \
  ./mcp/search-docs/node_modules/.bin/tsx \
  --tsconfig ./mcp/search-docs/tsconfig.json \
  ./mcp/search-docs/server.ts
```

## Claude Desktop

Replace the repository path, database URL, API key, and database user ID with local values. Do not commit credentials.

```json
{
  "mcpServers": {
    "search-docs": {
      "command": "/absolute/path/to/my-groq-stream-app/mcp/search-docs/node_modules/.bin/tsx",
      "args": [
        "--tsconfig",
        "/absolute/path/to/my-groq-stream-app/mcp/search-docs/tsconfig.json",
        "/absolute/path/to/my-groq-stream-app/mcp/search-docs/server.ts"
      ],
      "env": {
        "MCP_SEARCH_DOCS_USER_ID": "your-database-user-id",
        "DATABASE_URL": "postgresql://user:password@localhost:5432/rag_db",
        "GEMINI_API_KEY": "your-gemini-api-key"
      }
    }
  }
}
```
