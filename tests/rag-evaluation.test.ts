import assert from "node:assert/strict";
import test from "node:test";
import { fuseRankedChunks } from "../lib/rag/hybrid-search";
import {
  ChunkSizeCache,
  createEvaluationPacer,
} from "../lib/rag/evaluation-support";
import {
  createEvaluationCitationDiagnostics,
  createEvaluationCitationSourceMapping,
  createEvaluationKeywordSearchLog,
  createEvaluationRetrievalTrace,
} from "../lib/rag/evaluation-trace";
import { mapAnswerCitations } from "../lib/rag/answer";
import {
  createRetrievalLogDetails,
  createRetrievalTrace,
} from "../lib/rag/retrieval-trace";
import {
  determineAnswerPath,
  DOCUMENT_RELEVANCE_THRESHOLD,
  evaluateGroundedSubQueries,
  isDocumentRelevant,
  mergeGroundedChunks,
} from "../lib/rag/grounding";

type EvalChunk = {
  chunk_id: string;
  content: string;
};

type RetrievalCase = {
  name: string;
  expectedChunkId: string;
  expectedEvidence: string;
  vectorResults: EvalChunk[];
  keywordResults: EvalChunk[];
};

function chunk(chunkId: string, content: string): EvalChunk {
  return { chunk_id: chunkId, content };
}

test("grounding routes only on the named relevance threshold and explicit general mode", () => {
  assert.equal(isDocumentRelevant(DOCUMENT_RELEVANCE_THRESHOLD), true);
  assert.equal(isDocumentRelevant(DOCUMENT_RELEVANCE_THRESHOLD - 0.001), false);
  assert.equal(determineAnswerPath(1, false), "document");
  assert.equal(determineAnswerPath(0, false), "not-in-document");
  assert.equal(determineAnswerPath(0, true), "general");
  assert.equal(determineAnswerPath(1, true), "document");
});

test("merged retrieval deduplicates chunks and reserves a result for each covered sub-query", () => {
  const firstTopic = [
    { chunk_id: "break", hybrid_score: 0.1, similarity: 0.8 },
    { chunk_id: "shared", hybrid_score: 0.05, similarity: 0.7 },
  ];
  const secondTopic = [
    { chunk_id: "continue", hybrid_score: 0.06, similarity: 0.75 },
    { chunk_id: "shared", hybrid_score: 0.2, similarity: 0.85 },
  ];

  const merged = mergeGroundedChunks([firstTopic, secondTopic], 2);

  assert.deepEqual(
    merged.map(({ chunk_id }) => chunk_id).sort(),
    ["break", "shared"],
  );
  assert.equal(merged.filter(({ chunk_id }) => chunk_id === "shared").length, 1);
  assert.equal(
    merged.find(({ chunk_id }) => chunk_id === "shared")?.hybrid_score,
    0.2,
  );
});

test("grounding fixtures cover the requested document and abstention questions", () => {
  const scenarios = [
    {
      question: "What does the unary plus operator do?",
      groups: [{
        query: "What does the unary plus operator do?",
        candidates: [{
          chunk_id: "unary-plus",
          page_number: 5,
          similarity: 0.81,
          hybrid_score: 0.032,
        }],
      }],
      expectedPath: "document",
      expectedPages: [5],
    },
    {
      question: "Which values count as false inside a condition?",
      groups: [{
        query: "Which values count as false inside a condition?",
        candidates: [{
          chunk_id: "falsy-values",
          page_number: 7,
          similarity: 0.78,
          hybrid_score: 0.031,
        }],
      }],
      expectedPath: "document",
      expectedPages: [7],
    },
    {
      question: "equality",
      groups: [{
        query: "equality",
        candidates: [{
          chunk_id: "equality-low-confidence",
          page_number: 6,
          similarity: 0.54,
          hybrid_score: 0.03,
        }],
      }],
      expectedPath: "not-in-document",
      expectedPages: [],
    },
    {
      question: "Compare break, continue, and loops in general.",
      groups: [
        {
          query: "What does break do in a loop?",
          candidates: [{
            chunk_id: "break",
            page_number: 10,
            similarity: 0.84,
            hybrid_score: 0.033,
          }],
        },
        {
          query: "What does continue do in a loop?",
          candidates: [{
            chunk_id: "continue",
            page_number: 10,
            similarity: 0.82,
            hybrid_score: 0.032,
          }],
        },
        {
          query: "How do loops work?",
          candidates: [{
            chunk_id: "loops",
            page_number: 9,
            similarity: 0.76,
            hybrid_score: 0.031,
          }],
        },
      ],
      expectedPath: "document",
      expectedPages: [9, 10],
    },
    {
      question: "Explain the ternary operator and promises.",
      groups: [
        {
          query: "How does the ternary operator choose a value?",
          candidates: [{
            chunk_id: "ternary",
            page_number: 7,
            similarity: 0.79,
            hybrid_score: 0.032,
          }],
        },
        {
          query: "What are JavaScript promises?",
          candidates: [],
        },
      ],
      expectedPath: "document",
      expectedPages: [7],
    },
    {
      question: "How does JavaScript handle promises?",
      groups: [{
        query: "How does JavaScript handle promises?",
        candidates: [],
      }],
      expectedPath: "not-in-document",
      expectedPages: [],
    },
    {
      question: "What are JavaScript classes?",
      groups: [{
        query: "What are JavaScript classes?",
        candidates: [],
      }],
      expectedPath: "not-in-document",
      expectedPages: [],
    },
  ];

  for (const scenario of scenarios) {
    const evaluated = evaluateGroundedSubQueries(scenario.groups, 5);
    const path = determineAnswerPath(evaluated.coveredSubQueries.length, false);
    const pages = [...new Set(
      evaluated.chunks
        .map(({ page_number }) => page_number)
        .filter((page): page is number => page !== null),
    )].sort((left, right) => left - right);

    assert.equal(path, scenario.expectedPath, scenario.question);
    assert.deepEqual(pages, scenario.expectedPages, scenario.question);
    if (scenario.question === "Explain the ternary operator and promises.") {
      assert.deepEqual(evaluated.coveredSubQueries, [
        "How does the ternary operator choose a value?",
      ]);
      assert.deepEqual(evaluated.uncoveredSubQueries, [
        "What are JavaScript promises?",
      ]);
    }
  }
});

const retrievalCases: RetrievalCase[] = [
  {
    name: "exact error identifier",
    expectedChunkId: "error-417",
    expectedEvidence: "ERR_AUTH_417",
    vectorResults: [
      chunk("auth-overview", "General account authentication behavior."),
      chunk("password-reset", "Password reset and account recovery."),
      chunk("login-errors", "Common login errors and their meanings."),
      chunk("session-expiry", "Expired sessions require signing in again."),
      chunk("auth-policy", "Authentication policy for account access."),
      chunk("error-417", "ERR_AUTH_417 indicates a rejected authentication token."),
    ],
    keywordResults: [
      chunk("error-417", "ERR_AUTH_417 indicates a rejected authentication token."),
      chunk("auth-policy", "Authentication policy for account access."),
    ],
  },
  {
    name: "semantic-only question",
    expectedChunkId: "retry-policy",
    expectedEvidence: "retry after 30 seconds",
    vectorResults: [
      chunk("retry-policy", "When rate limited, retry after 30 seconds."),
      chunk("other-errors", "Unexpected service errors should be reported."),
    ],
    keywordResults: [],
  },
  {
    name: "exact product code",
    expectedChunkId: "sku-qz9",
    expectedEvidence: "SKU QZ-9",
    vectorResults: [
      chunk("product-guide", "The product guide describes available items."),
      chunk("returns", "Returns are accepted within 30 days."),
      chunk("shipping", "Shipping time depends on destination."),
      chunk("inventory", "Inventory is updated every hour."),
      chunk("catalog", "The catalog lists current products."),
      chunk("sku-qz9", "SKU QZ-9 is the compact replacement filter."),
    ],
    keywordResults: [
      chunk("sku-qz9", "SKU QZ-9 is the compact replacement filter."),
    ],
  },
];

test("retrieval eval fixture compares vector baseline with reciprocal-rank fusion", () => {
  const topK = 3;
  const baselineHits = retrievalCases.filter((retrievalCase) =>
    retrievalCase.vectorResults
      .slice(0, topK)
      .some((result) => result.chunk_id === retrievalCase.expectedChunkId),
  );
  const hybridResults = retrievalCases.map((retrievalCase) =>
    fuseRankedChunks(
      retrievalCase.vectorResults,
      retrievalCase.keywordResults,
      topK,
    ),
  );
  const hybridHits = retrievalCases.filter((retrievalCase, index) =>
    hybridResults[index].some(
      (result) => result.chunk_id === retrievalCase.expectedChunkId,
    ),
  );
  const hybridEvidenceHits = retrievalCases.filter(
    (retrievalCase, index) =>
      hybridResults[index].some(
        (result) =>
          result.chunk_id === retrievalCase.expectedChunkId &&
          result.content.includes(retrievalCase.expectedEvidence),
      ),
  );

  assert.equal(baselineHits.length, 1);
  assert.equal(hybridHits.length, 3);
  assert.equal(hybridEvidenceHits.length, 3);
  assert.deepEqual(
    hybridResults[0].slice(0, 1).map((result) => result.chunk_id),
    ["error-417"],
  );
  assert.deepEqual(
    hybridResults[2].slice(0, 1).map((result) => result.chunk_id),
    ["sku-qz9"],
  );
});

test("RRF preserves a single-source candidate and records source ranks", () => {
  const vectorResult = chunk("semantic", "Semantic result.");
  const keywordResult = chunk("identifier", "ERR_27 result.");
  const fused = fuseRankedChunks(
    [vectorResult],
    [keywordResult],
    2,
  );

  assert.deepEqual(
    fused.map(({ chunk_id, vector_rank, keyword_rank }) => ({
      chunk_id,
      vector_rank,
      keyword_rank,
    })),
    [
      { chunk_id: "identifier", vector_rank: null, keyword_rank: 1 },
      { chunk_id: "semantic", vector_rank: 1, keyword_rank: null },
    ],
  );
});

test("chunk variants reuse cached chunks and embeddings only at the same size", async () => {
  const cache = new ChunkSizeCache<{ chunkSize: number; embeddings: number[] }>();
  const loads: number[] = [];
  const load = (chunkSize: number) => async () => {
    loads.push(chunkSize);
    return { chunkSize, embeddings: [chunkSize] };
  };

  const first500 = await cache.getOrCreate(500, load(500));
  const reused500 = await cache.getOrCreate(500, load(500));
  const separate300 = await cache.getOrCreate(300, load(300));

  assert.equal(first500, reused500);
  assert.deepEqual(separate300, { chunkSize: 300, embeddings: [300] });
  assert.deepEqual(loads, [500, 300]);
  assert.equal(cache.cachedReuses, 1);
});

test("evaluation pacer waits only between requests and skips timers at zero", async () => {
  const waits: number[] = [];
  const paced = createEvaluationPacer(25, async (milliseconds) => {
    waits.push(milliseconds);
  });
  const excluded: number[] = [];

  await paced((milliseconds) => excluded.push(milliseconds));
  await paced((milliseconds) => excluded.push(milliseconds));
  await paced((milliseconds) => excluded.push(milliseconds));

  assert.deepEqual(waits, [25, 25]);
  assert.deepEqual(excluded, [25, 25]);

  const zeroDelayWaits: number[] = [];
  const unpaced = createEvaluationPacer(0, async (milliseconds) => {
    zeroDelayWaits.push(milliseconds);
  });
  await unpaced();
  await unpaced();
  assert.deepEqual(zeroDelayWaits, []);
});

test("retrieval trace matches the prompt context and logs metadata only", () => {
  const sourceChunk = {
    chunk_id: "chunk-1",
    document_id: "doc-1",
    source_file: "javascript-guide.pdf",
    page_number: 4,
    section_title: "Comparisons",
    content: "Sensitive document passage text.",
    token_count: 7,
    similarity: 0.875,
  };
  const fused = fuseRankedChunks([sourceChunk], [sourceChunk], 1);
  const trace = createRetrievalTrace({
    originalQuery: "private original question",
    searchQuery: "normalized search terms",
    queryRewritten: true,
    rerankingEnabled: false,
    searchTrace: {
      vectorCandidates: [{ rank: 1, chunk: sourceChunk }],
      keywordCandidates: [{ rank: 1, score: 0.75, chunk: sourceChunk }],
      fusedCandidates: fused,
    },
    finalChunks: fused,
  });
  const logs = JSON.stringify(createRetrievalLogDetails(trace));

  assert.equal(
    trace.promptContext,
    " [1] Source: javascript-guide.pdf (page 4, Comparisons)\nSensitive document passage text."
      .trimStart(),
  );
  assert.deepEqual(trace.promptChunks.map(({ label }) => label), ["[1]"]);
  assert.equal(trace.fusedCandidates[0]?.rrfScore, fused[0]?.hybrid_score);
  assert.equal(trace.vectorCandidates[0]?.rank, 1);
  assert.equal(trace.keywordCandidates[0]?.keywordScore, 0.75);
  assert.equal(logs.includes("ts_rank_cd"), true);
  assert.equal(logs.includes("Reciprocal Rank Fusion"), true);
  assert.equal(logs.includes("Sensitive document passage text."), false);
  assert.equal(logs.includes("private original question"), false);
  assert.equal(logs.includes("normalized search terms"), false);
});

test("evaluation trace records candidate rankings and exact model prompt", () => {
  const sourceChunk = {
    chunk_id: "chunk-1",
    document_id: "doc-1",
    source_file: "javascript-guide.pdf",
    page_number: 4,
    section_title: "Comparisons",
    content: "Strict equality compares both value and type.",
    token_count: 9,
    similarity: 0.875,
  };
  const fusedCandidates = fuseRankedChunks(
    [sourceChunk],
    [sourceChunk],
    1,
  );
  const trace = createEvaluationRetrievalTrace({
    requestId: "request-1",
    variant: {
      name: "Hybrid RRF",
      chunkSize: 500,
      strategy: "hybrid",
      rewrite: false,
      rerank: false,
    },
    question: {
      id: "q-1",
      question: "What does strict equality compare?",
    },
    searchQuery: "What does strict equality compare?",
    topK: 1,
    searchTrace: {
      vectorCandidates: [{ rank: 1, chunk: sourceChunk }],
      keywordCandidates: [{ rank: 1, score: 0.75, chunk: sourceChunk }],
      fusedCandidates,
    },
    promptChunks: [sourceChunk],
    prompt: {
      sources: [{
        id: 1,
        chunkId: "chunk-1",
        sourceFile: "javascript-guide.pdf",
        pageNumber: 4,
        sectionTitle: "Comparisons",
      }],
      context:
        "[1] Source: javascript-guide.pdf (page 4, Comparisons)\nStrict equality compares both value and type.",
      system: "Exact system prompt containing the labeled document context.",
    },
  });

  assert.equal(trace.event, "rag.eval.retrieval.trace");
  assert.equal(trace.requestId, "request-1");
  assert.deepEqual(trace.ranking.vectorCandidates[0], {
    rank: 1,
    chunkId: "chunk-1",
    sourceFile: "javascript-guide.pdf",
    pageNumber: 4,
    sectionTitle: "Comparisons",
    tokenCount: 9,
    similarity: 0.875,
  });
  assert.equal(trace.ranking.keywordCandidates[0]?.keywordScore, 0.75);
  assert.equal(trace.ranking.fusion?.method, "Reciprocal Rank Fusion");
  assert.equal(trace.variant.topK, 1);
  assert.equal(trace.prompt.chunks[0]?.label, "[1]");
  assert.equal(trace.prompt.chunks[0]?.chunkId, "chunk-1");
  assert.equal(trace.prompt.context.includes("Strict equality compares"), true);
  assert.equal(
    trace.prompt.system,
    "Exact system prompt containing the labeled document context.",
  );
});

test("evaluation trace does not report fusion for the vector-only baseline", () => {
  const sourceChunk = {
    chunk_id: "vector-chunk",
    document_id: "doc-1",
    source_file: "javascript-guide.pdf",
    page_number: 2,
    section_title: "Values",
    content: "Numbers are primitive values.",
    token_count: 5,
    similarity: 0.9,
  };
  const trace = createEvaluationRetrievalTrace({
    requestId: "request-2",
    variant: {
      name: "Vector-only baseline",
      chunkSize: 500,
      strategy: "vector",
      rewrite: false,
      rerank: false,
    },
    question: { id: "q-2", question: "What are numbers?" },
    searchQuery: "What are numbers?",
    topK: 1,
    searchTrace: {
      vectorCandidates: [{ rank: 1, chunk: sourceChunk }],
      keywordCandidates: [],
      fusedCandidates: [],
    },
    promptChunks: [sourceChunk],
    prompt: {
      sources: [{
        id: 1,
        chunkId: "vector-chunk",
        sourceFile: "javascript-guide.pdf",
        pageNumber: 2,
        sectionTitle: "Values",
      }],
      context: "[1] Source: javascript-guide.pdf (page 2, Values)\nNumbers are primitive values.",
      system: "Answer from the provided excerpt.",
    },
  });

  assert.equal(trace.ranking.fusion, null);
  assert.deepEqual(trace.ranking.keywordCandidates, []);
  assert.equal(trace.prompt.chunks[0]?.chunkId, "vector-chunk");
});

test("evaluation citation diagnostics resolve valid labels and retain invalid labels", () => {
  const sources = [{
    id: 1,
    chunkId: "page-six-chunk",
    sourceFile: "js-intro.pdf",
    pageNumber: 6,
    sectionTitle: "Comparison Operators",
  }];
  const answer = "Loose equality coerces types; strict equality does not [1]. [9]";
  const parsed = mapAnswerCitations(answer, sources);
  const mapping = createEvaluationCitationSourceMapping({
    requestId: "request-citations",
    variantName: "Hybrid RRF",
    questionId: "comparison-operators",
    sources,
  });
  const diagnostics = createEvaluationCitationDiagnostics({
    requestId: "request-citations",
    questionId: "comparison-operators",
    variantName: "Hybrid RRF",
    generatedAnswer: answer,
    parsedAnswer: parsed.answer,
    extractedCitations: parsed.citations,
    sources,
    expectedSourceFile: "js-intro.pdf",
    expectedPages: [6],
    mustAbstain: false,
    citationCorrect: parsed.citations.some(
      (citation) => [6].includes(citation.pageNumber ?? -1),
    ),
  });

  assert.deepEqual(mapping.mappings, [{
    label: "[1]",
    chunkId: "page-six-chunk",
    sourceFile: "js-intro.pdf",
    pageNumber: 6,
    sectionTitle: "Comparison Operators",
    retrievalRank: 1,
  }]);
  assert.deepEqual(diagnostics.extractedCitationLabels, ["[1]", "[9]"]);
  assert.deepEqual(diagnostics.invalidCitationLabels, ["[9]"]);
  assert.deepEqual(diagnostics.resolvedCitations, [{
    label: "[1]",
    chunkId: "page-six-chunk",
    sourceFile: "js-intro.pdf",
    pageNumber: 6,
    sectionTitle: "Comparison Operators",
  }]);
  assert.equal(diagnostics.citationAccuracy, true);
  assert.match(diagnostics.reason, /matches an expected page/);
});

test("evaluation citation diagnostics report answers without markers", () => {
  const sources = [{
    id: 1,
    chunkId: "page-six-chunk",
    sourceFile: "js-intro.pdf",
    pageNumber: 6,
    sectionTitle: "Comparison Operators",
  }];
  const generatedAnswer = "Loose equality may coerce values.";
  const parsed = mapAnswerCitations(generatedAnswer, sources);
  const diagnostics = createEvaluationCitationDiagnostics({
    requestId: "request-no-citations",
    questionId: "comparison-operators",
    variantName: "Hybrid RRF",
    generatedAnswer,
    parsedAnswer: parsed.answer,
    extractedCitations: parsed.citations,
    sources,
    expectedSourceFile: "js-intro.pdf",
    expectedPages: [6],
    mustAbstain: false,
    citationCorrect: false,
  });

  assert.equal(diagnostics.containsCitationMarkers, false);
  assert.deepEqual(diagnostics.extractedCitationLabels, []);
  assert.deepEqual(diagnostics.actualCitations, []);
  assert.equal(
    diagnostics.reason,
    "The generated answer contains no numeric citation markers.",
  );
});

test("keyword-search diagnostics distinguish an empty query from no matching rows", () => {
  const noMatches = createEvaluationKeywordSearchLog({
    requestId: "request-keyword",
    questionId: "comparison-operators",
    variantName: "Hybrid RRF",
    query: "How do equality operators differ?",
    queryWasEmpty: false,
    candidates: [],
  });
  const emptyQuery = createEvaluationKeywordSearchLog({
    requestId: "request-empty-query",
    questionId: "comparison-operators",
    variantName: "Hybrid RRF",
    query: " ",
    queryWasEmpty: true,
    candidates: [],
  });

  assert.equal(
    noMatches.noMatchReason,
    "no-rows-matched-plainto_tsquery-and-search-filters",
  );
  assert.equal(emptyQuery.noMatchReason, "empty-query");
  assert.equal(noMatches.textSearchConfiguration, "simple");
});
