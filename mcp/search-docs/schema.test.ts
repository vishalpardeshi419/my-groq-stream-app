import assert from "node:assert/strict";
import test from "node:test";
import { searchDocsInputSchema } from "./schema";

test("search_docs validates its query and top_k input", () => {
  assert.deepEqual(searchDocsInputSchema.parse({ query: "  account policy " }), {
    query: "account policy",
    top_k: 3,
  });
  assert.equal(
    searchDocsInputSchema.safeParse({ query: " " }).success,
    false,
  );
  assert.equal(
    searchDocsInputSchema.safeParse({ query: "policy", top_k: 0 }).success,
    false,
  );
  assert.equal(
    searchDocsInputSchema.safeParse({ query: "policy", extra: true }).success,
    false,
  );
});
