import assert from "node:assert/strict";
import Module from "node:module";
import path from "node:path";
import { mock } from "node:test";
import { getDatabasePool } from "../../lib/database";
import { createChatTools } from "../../lib/chat-tools";

async function main() {
  const [chatId, approvalId] = process.argv.slice(2);
  assert.ok(chatId);
  const resolver = Module as unknown as {
    _resolveFilename: (request: string, ...rest: unknown[]) => string;
  };
  const original = resolver._resolveFilename;
  resolver._resolveFilename = function (request, ...rest) {
    return request === "server-only"
      ? path.join(process.cwd(), "tests/support/server-only.cjs")
      : original.call(this, request, ...rest);
  };
  try {
    const { POST } = await import("../../app/api/chat/route");
    const { auth } = await import("../../lib/auth");
    mock.method(auth.api, "getSession", (async () => ({ user: { id: "chat-db-test-owner" } })) as never);
    if (approvalId) {
      const response = await POST(new Request("http://localhost/api/chat", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ chatId, approvalResponses: [{ id: approvalId, approved: true }] }),
      }));
      const body = await response.text();
      assert.equal(response.status, 200, body);
    }
    const tool = createChatTools(chatId).get_record;
    assert.ok(tool.execute);
    const result = await tool.execute({ record_id: "123" }, {
      toolCallId: "restart-read",
      messages: [],
      context: {},
    });
    console.log(`RESTART_RESULT ${JSON.stringify(result)}`);
  } finally {
    resolver._resolveFilename = original;
    mock.restoreAll();
    await getDatabasePool().end();
  }
}

main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
