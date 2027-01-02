import "server-only";

import * as z from "zod/mini";

/** Where the API is, and whether its host asks who is calling before it lets a call through. */
export interface ApiAddress {
  origin: string;
  locked: boolean;
}

const API_PROJECT = "goldenhour-api";
// A preview of the API on Vercel. The token that opens it is sent to no other kind of address.
const PREVIEW_HOST = /^goldenhour-api-git-[a-z0-9-]+\.vercel\.app$/;
// The API on this computer, which asks for no token and gets none.
const LOCAL_ORIGIN = /^http:\/\/(?:127\.0\.0\.1|localhost):\d{1,5}$/;
const DEFAULT_LOCAL_ORIGIN = "http://127.0.0.1:8000";

const relatedProjectsSchema = z.array(
  z.object({
    project: z.object({ name: z.string() }),
    preview: z.object({ branch: z.optional(z.string()) }),
  }),
);

/** The API's preview for the same branch, as Vercel lists it (`relatedProjects` in vercel.json). */
function previewHost(listed: string | undefined): string | undefined {
  try {
    const projects = relatedProjectsSchema.parse(JSON.parse(listed ?? "[]"));
    return projects.find(({ project }) => project.name === API_PROJECT)?.preview.branch;
  } catch {
    return undefined;
  }
}

/**
 * Finds the API.
 *
 * @param environment The environment variables.
 * @returns Its address, or null when this website may not call one. That includes any deployment
 *   other than a preview: the site is not public yet (milestone M6).
 */
export function findApi(environment: Record<string, string | undefined>): ApiAddress | null {
  if (environment.VERCEL) {
    const host = previewHost(environment.VERCEL_RELATED_PROJECTS);
    if (environment.VERCEL_ENV !== "preview" || !host || !PREVIEW_HOST.test(host)) return null;
    return { origin: `https://${host}`, locked: true };
  }
  const origin = environment.GOLDENHOUR_API_ORIGIN ?? DEFAULT_LOCAL_ORIGIN;
  return LOCAL_ORIGIN.test(origin) ? { origin, locked: false } : null;
}
