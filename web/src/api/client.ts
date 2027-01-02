import type * as z from "zod/mini";

import { type ModelCard, modelCardSchema, type Problem, problemSchema } from "./schemas";

/** What came back: the data, or the error. The error is null when it is not one of the API's. */
export type Answer<T> = { ok: true; data: T } | { ok: false; problem: Problem | null };

// The browser only ever talks to this website, which passes the call on (src/server/call-api.ts).
async function ask<T>(
  path: `/api/v1/${string}`,
  schema: z.ZodMiniType<T>,
  init?: RequestInit,
): Promise<Answer<T>> {
  try {
    const response = await fetch(path, init);
    const body: unknown = await response.json();
    if (response.ok) return { ok: true, data: schema.parse(body) };
    return { ok: false, problem: problemSchema.parse(body) };
  } catch {
    return { ok: false, problem: null };
  }
}

/** Asks which model answers. It also starts the API, if it was asleep. */
export function fetchModel(): Promise<Answer<ModelCard>> {
  return ask("/api/v1/model", modelCardSchema);
}
