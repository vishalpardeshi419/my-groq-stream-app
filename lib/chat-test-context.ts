import { AsyncLocalStorage } from "node:async_hooks";
import type { LanguageModel } from "ai";
import type { retrieveDocumentChunksWithTrace } from "@/lib/rag/retrieve";
import type { OrderStore } from "@/lib/order-store";

type ChatTestOverrides = {
  model?: LanguageModel;
  retrieve?: typeof retrieveDocumentChunksWithTrace;
  orderStore?: OrderStore;
  maxRunWallClockMs?: number;
  onDocumentToolResult?: (event: {
    tool: "search_docs";
    input: { query: string; top_k: number };
    output: unknown;
  }) => void;
};

const storage = new AsyncLocalStorage<ChatTestOverrides>();

export function withChatTestOverrides<T>(overrides: ChatTestOverrides, run: () => T): T {
  if (process.env.NODE_ENV !== "test") {
    throw new Error("Chat test overrides are only available in the test environment.");
  }
  return storage.run(overrides, run);
}

export function enterChatTestOverrides(overrides: ChatTestOverrides) {
  if (process.env.NODE_ENV !== "test") {
    throw new Error("Chat test overrides are only available in the test environment.");
  }
  storage.enterWith({ ...storage.getStore(), ...overrides });
}

export function getChatTestOverrides() {
  return process.env.NODE_ENV === "test" ? storage.getStore() : undefined;
}
