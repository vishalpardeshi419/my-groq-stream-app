import { z } from "zod/v4";

export const searchDocsInputSchema = z
  .object({
    query: z
      .string()
      .trim()
      .min(1)
      .max(1_000)
      .describe("Focused question or search phrase about uploaded documents."),
    top_k: z
      .number()
      .int()
      .min(1)
      .max(3)
      .default(3)
      .describe("Maximum number of matching chunks to return (1–3)."),
  })
  .strict();

export const searchDocsOutputSchema = z.object({
  results: z.array(
    z.object({
      source_id: z.string(),
      document_id: z.string(),
      source_file: z.string(),
      page: z.number().int().nullable(),
      score: z.number(),
      text: z.string(),
    }),
  ),
});

export type SearchDocsInput = z.infer<typeof searchDocsInputSchema>;
export type SearchDocsOutput = z.infer<typeof searchDocsOutputSchema>;
