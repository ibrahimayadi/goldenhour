import "server-only";

import { getVercelOidcToken } from "@vercel/oidc";
import type * as z from "zod/mini";

import { type Problem, problemSchema } from "../api/schemas";
import { type ApiAddress, findApi } from "./api-address";

// Vercel opens a locked deployment to a project it trusts, which proves who it is with this header.
const TOKEN_HEADER = "x-vercel-trusted-oidc-idp-token";
const REQUEST_ID_HEADER = "x-request-id";
// The API sleeps when nobody uses it, and took about 4 seconds to start at most (ADR-0035).
const TIMEOUT_MS = 20_000;
// The API's own limit, in bytes. A call is under 1,000.
const LARGEST_REQUEST = 16 * 1024;

const NOT_CONNECTED = "The website is not connected to the model.";
const NO_ANSWER = "The model did not answer. Try again in a moment.";

type Failure =
  "no_address" | "no_token" | "cut_off" | "timeout" | "unreachable" | "refused" | "unexpected";

/** Writes why a call failed: a word and a status, never what was sent or any part of the token. */
function logFailure(reason: Failure, status?: number): void {
  console.error(JSON.stringify({ event: "api_call_failed", reason, status }));
}

function problem(status: number, title: string, detail: string): Response {
  const body: Problem = {
    type: "about:blank",
    title,
    status,
    detail,
    request_id: null,
    errors: [],
  };
  return answer(status, body, null);
}

/** Builds an answer from checked data alone. No header of the API's is passed on but its ID. */
function answer(status: number, body: unknown, requestId: string | null): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "content-type": status < 400 ? "application/json" : "application/problem+json",
      "cache-control": "no-store",
      ...(requestId ? { [REQUEST_ID_HEADER]: requestId } : {}),
    },
  });
}

/**
 * Reads Vercel's short-lived proof of who is calling: for each call, and it is kept nowhere.
 *
 * Only for a website that runs on Vercel. Elsewhere, this function of Vercel's would look for a
 * token with the login of whoever owns the computer.
 */
async function readToken(): Promise<string | null> {
  try {
    return await getVercelOidcToken();
  } catch {
    return null;
  }
}

function send(
  api: ApiAddress,
  token: string | null,
  path: string,
  body?: Uint8Array<ArrayBuffer>,
): Promise<Response> {
  const headers = new Headers({ accept: "application/json" });
  if (body !== undefined) headers.set("content-type", "application/json");
  if (api.locked && token) headers.set(TOKEN_HEADER, token);
  return fetch(`${api.origin}${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers,
    body: body ?? null,
    cache: "no-store",
    // A redirect would carry the token to an address that nobody checked.
    redirect: "manual",
    signal: AbortSignal.timeout(TIMEOUT_MS),
  });
}

/** Reads what a visitor sent, or gives the problem with it. Stops once it is over the limit. */
async function readBody(request: Request): Promise<Uint8Array<ArrayBuffer> | Response> {
  const tooLarge = () => problem(413, "Content Too Large", "The request is too large.");
  if (Number(request.headers.get("content-length")) > LARGEST_REQUEST) return tooLarge();
  const parts: Uint8Array[] = [];
  let size = 0;
  try {
    // Leaving the loop cancels the rest.
    for await (const part of request.body ?? []) {
      size += part.byteLength;
      if (size > LARGEST_REQUEST) return tooLarge();
      parts.push(part);
    }
  } catch {
    logFailure("cut_off");
    return problem(400, "Bad Request", "The request did not arrive whole.");
  }
  return Buffer.concat(parts);
}

/**
 * Passes one call on to the API, and its answer back.
 *
 * @param path The API's route. Only the routes of this website choose it, never a visitor.
 * @param schema What a successful answer must be.
 * @param visit The visitor's request, when its body is to be passed on. Nothing else of it is.
 * @returns The API's answer, or a problem (RFC 9457) that says no more than a visitor needs.
 */
export async function callApi(
  path: "/v1/model" | "/v1/triage",
  schema: z.ZodMiniType,
  visit?: Request,
): Promise<Response> {
  const api = findApi(process.env);
  if (!api) {
    logFailure("no_address");
    return problem(503, "Service Unavailable", NOT_CONNECTED);
  }
  const body = visit && (await readBody(visit));
  if (body instanceof Response) return body;
  const token = api.locked ? await readToken() : null;
  if (api.locked && !token) {
    logFailure("no_token");
    return problem(503, "Service Unavailable", NOT_CONNECTED);
  }
  let response: Response;
  let content: string;
  try {
    response = await send(api, token, path, body);
    content = await response.text();
  } catch (error) {
    const timedOut = error instanceof DOMException && error.name === "TimeoutError";
    logFailure(timedOut ? "timeout" : "unreachable");
    return timedOut
      ? problem(504, "Gateway Timeout", NO_ANSWER)
      : problem(502, "Bad Gateway", NO_ANSWER);
  }
  const checked = (response.ok ? schema : problemSchema).safeParse(parseJson(content));
  if (!checked.success) {
    // Not the API's words: most likely its host's login page, or no preview of this branch.
    logFailure(response.ok ? "unexpected" : "refused", response.status);
    return problem(502, "Bad Gateway", NO_ANSWER);
  }
  return answer(response.status, checked.data, response.headers.get(REQUEST_ID_HEADER));
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}
