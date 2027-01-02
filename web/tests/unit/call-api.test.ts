import { createServer } from "node:http";
import type { AddressInfo } from "node:net";

import { getVercelOidcToken } from "@vercel/oidc";
import { beforeEach, describe, expect, test, vi } from "vitest";

import contract from "../../openapi.json";

import { problemSchema } from "@/api/schemas";
import { GET } from "@/app/api/v1/model/route";
import { POST } from "@/app/api/v1/triage/route";

// Vercel's own function would use the login of this computer's owner when it finds no token.
vi.mock("@vercel/oidc", () => ({ getVercelOidcToken: vi.fn() }));

const TOKEN = "planted-token-that-must-not-leak";
const TOKEN_HEADER = "x-vercel-trusted-oidc-idp-token";
const HOST = "goldenhour-api-git-some-branch-some-team.vercel.app";
const [call] = contract.components.schemas.Call.examples;

const triage = {
  risk: 0.5,
  priority: "P2",
  factors: [{ feature: "speed_limit", label: "Speed limit", contribution: -0.1 }],
  model_version: "invented",
};
const refusal = {
  type: "about:blank",
  title: "Unprocessable Content",
  status: 422,
  detail: "The request is not valid.",
  request_id: "0123",
  errors: [{ location: "body/speed_limit", detail: "Input should be 20, 30, 40, 50, 60 or 70" }],
};

/** Everything that the code wrote to its log. */
let logged: string[];

beforeEach(() => {
  logged = [];
  for (const method of ["error", "warn", "log", "info"] as const) {
    vi.spyOn(console, method).mockImplementation((...words: unknown[]) => {
      logged.push(words.map(String).join(" "));
    });
  }
  vi.mocked(getVercelOidcToken).mockReset().mockResolvedValue(TOKEN);
});

function runOnVercel(): void {
  vi.stubEnv("VERCEL", "1");
  vi.stubEnv("VERCEL_ENV", "preview");
  vi.stubEnv(
    "VERCEL_RELATED_PROJECTS",
    JSON.stringify([{ project: { name: "goldenhour-api" }, preview: { branch: HOST } }]),
  );
}

/** Replaces the network, and keeps the requests that were sent. */
function network(reply: () => Response | Promise<Response>): Request[] {
  const sent: Request[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn((input: string, init: RequestInit) => {
      sent.push(new Request(input, init));
      return Promise.resolve().then(reply);
    }),
  );
  return sent;
}

function visit(body: unknown = call): Promise<Response> {
  const text = typeof body === "string" ? body : JSON.stringify(body);
  return POST(new Request("https://site.example/api/v1/triage", { method: "POST", body: text }));
}

/** A request that arrives in parts. */
function upload(body: ReadableStream<Uint8Array>): Request {
  const parts = { method: "POST", body, duplex: "half" } as RequestInit;
  return new Request("https://site.example/api/v1/triage", parts);
}

async function everythingIn(response: Response): Promise<string> {
  return [...response.headers].flat().join(" ") + (await response.text()) + logged.join(" ");
}

describe("a website on Vercel", () => {
  beforeEach(runOnVercel);

  test("sends the call, unchanged, with the token to the API's preview", async () => {
    const sent = network(() => Response.json(triage));
    const response = await visit();
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual(triage);
    expect(sent).toHaveLength(1);
    expect(sent[0]?.url).toBe(`https://${HOST}/v1/triage`);
    expect(sent[0]?.headers.get(TOKEN_HEADER)).toBe(TOKEN);
    expect(sent[0]?.redirect).toBe("manual");
    expect(await sent[0]?.json()).toEqual(call);
  });

  test("passes on nothing of the visitor's request but its body", async () => {
    const sent = network(() => Response.json(triage));
    await POST(
      new Request("https://site.example/api/v1/triage?to=https://evil.example", {
        method: "POST",
        body: JSON.stringify(call),
        headers: { cookie: "session=secret", authorization: "secret", [TOKEN_HEADER]: "forged" },
      }),
    );
    expect(sent[0]?.url).toBe(`https://${HOST}/v1/triage`);
    expect([...(sent[0]?.headers.keys() ?? [])].sort()).toEqual([
      "accept",
      "content-type",
      TOKEN_HEADER,
    ]);
    expect(sent[0]?.headers.get(TOKEN_HEADER)).toBe(TOKEN);
  });

  test("passes on no header of the API's answer but its ID", async () => {
    network(() =>
      Response.json(triage, {
        headers: { "set-cookie": "a=b", "x-request-id": "0123", "x-other": TOKEN },
      }),
    );
    const { headers } = await visit();
    expect(Object.fromEntries(headers)).toEqual({
      "cache-control": "no-store",
      "content-type": "application/json",
      "x-request-id": "0123",
    });
  });

  test("calls nobody without a token", async () => {
    vi.mocked(getVercelOidcToken).mockRejectedValue(new Error(`no login for ${TOKEN}`));
    const sent = network(() => Response.json(triage));
    const response = await visit();
    expect(response.status).toBe(503);
    expect(sent).toHaveLength(0);
    expect(logged).toEqual(['{"event":"api_call_failed","reason":"no_token"}']);
  });

  test("calls nobody when it does not know where the API is", async () => {
    vi.stubEnv("VERCEL_RELATED_PROJECTS", "[]");
    const sent = network(() => Response.json(triage));
    const response = await GET();
    expect(response.status).toBe(503);
    expect(sent).toHaveLength(0);
    expect(getVercelOidcToken).not.toHaveBeenCalled();
  });

  const failures: [string, () => Response | Promise<Response>, number, string][] = [
    [
      "the host's login page",
      () => new Response(null, { status: 302, headers: { location: `https://x/?t=${TOKEN}` } }),
      502,
      "refused",
    ],
    ["a page instead of data", () => new Response(`<p>${TOKEN}`, { status: 401 }), 502, "refused"],
    ["an answer that is not JSON", () => new Response(TOKEN), 502, "unexpected"],
    [
      "an answer with one field too many",
      () => Response.json({ ...triage, token: TOKEN }),
      502,
      "unexpected",
    ],
    [
      "a network failure",
      () => Promise.reject(new TypeError(`fetch failed with ${TOKEN}`)),
      502,
      "unreachable",
    ],
    [
      "no answer in time",
      () => Promise.reject(new DOMException(TOKEN, "TimeoutError")),
      504,
      "timeout",
    ],
  ];

  test.each(failures)(
    "%s tells the visitor and the log nothing more",
    async (_, reply, status, reason) => {
      network(reply);
      const response = await visit();
      expect(response.status).toBe(status);
      expect(response.headers.get("content-type")).toBe("application/problem+json");
      expect(problemSchema.safeParse(await response.clone().json()).success).toBe(true);
      expect(logged.join()).toContain(`"reason":"${reason}"`);
      expect(await everythingIn(response)).not.toContain(TOKEN);
    },
  );
});

describe("a website on this computer", () => {
  test("gives the API no token, even if there is one", async () => {
    vi.stubEnv("VERCEL_OIDC_TOKEN", TOKEN);
    const sent = network(() => Response.json(triage));
    const response = await visit();
    expect(response.status).toBe(200);
    expect(sent[0]?.headers.has(TOKEN_HEADER)).toBe(false);
    expect(getVercelOidcToken).not.toHaveBeenCalled();
  });

  test("passes the API's refusal on, with what to correct", async () => {
    network(() => Response.json(refusal, { status: 422 }));
    const response = await visit({});
    expect(response.status).toBe(422);
    expect(response.headers.get("content-type")).toBe("application/problem+json");
    expect(await response.json()).toEqual(refusal);
    expect(logged).toEqual([]);
  });

  test("leaves out of a refusal whatever a refusal should not have", async () => {
    network(() => Response.json({ ...refusal, trace: TOKEN }, { status: 422 }));
    expect(await (await visit({})).json()).toEqual(refusal);
  });

  test("refuses a request over the API's limit without sending it", async () => {
    const sent = network(() => Response.json(triage));
    expect((await visit("é".repeat(8 * 1024))).status).toBe(200);
    expect((await visit(`${"é".repeat(8 * 1024)}.`)).status).toBe(413);
    expect(sent).toHaveLength(1);
  });

  test("stops reading a request as soon as it is over the limit", async () => {
    const sent = network(() => Response.json(triage));
    let parts = 0;
    const cancel = vi.fn();
    const endless = new ReadableStream<Uint8Array>({
      pull(controller) {
        parts += 1;
        controller.enqueue(new Uint8Array(1024));
      },
      cancel,
    });
    const response = await POST(upload(endless));
    expect(response.status).toBe(413);
    expect(cancel).toHaveBeenCalled();
    // 17 parts are over the limit, and the stream keeps one or two ready.
    expect(parts).toBeLessThan(20);
    expect(sent).toHaveLength(0);
  });

  test("reads nothing of a request that says it is over the limit", async () => {
    const request = new Request("https://site.example/api/v1/triage", {
      method: "POST",
      body: "{}",
      headers: { "content-length": "16385" },
    });
    expect((await POST(request)).status).toBe(413);
    expect(request.bodyUsed).toBe(false);
  });

  test("passes on every byte as it came, wherever the parts were cut", async () => {
    const sent = network(() => Response.json(triage));
    // "é" in two halves, then a byte that no text holds.
    const halves = [[0xc3], [0xa9, 0xff]];
    const inParts = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const half of halves) controller.enqueue(Uint8Array.from(half));
        controller.close();
      },
    });
    await POST(upload(inParts));
    expect([...new Uint8Array((await sent[0]?.arrayBuffer()) ?? [])]).toEqual(halves.flat());
  });

  test("says so when a request breaks off, and logs no more than a word", async () => {
    const sent = network(() => Response.json(triage));
    const broken = new ReadableStream<Uint8Array>({
      pull(controller) {
        controller.error(new Error(`the connection of ${TOKEN} broke`));
      },
    });
    const response = await POST(upload(broken));
    expect(response.status).toBe(400);
    expect(problemSchema.parse(await response.json()).detail).toBe(
      "The request did not arrive whole.",
    );
    expect(logged).toEqual(['{"event":"api_call_failed","reason":"cut_off"}']);
    expect(sent).toHaveLength(0);
  });

  test("does not follow a redirect", async () => {
    const visited: string[] = [];
    const server = createServer((request, reply) => {
      visited.push(request.url ?? "");
      reply.writeHead(307, { location: "/elsewhere" }).end();
    });
    await new Promise<void>((ready) => server.listen(0, "127.0.0.1", ready));
    const { port } = server.address() as AddressInfo;
    vi.stubEnv("GOLDENHOUR_API_ORIGIN", `http://127.0.0.1:${String(port)}`);
    const response = await visit();
    server.close();
    expect(response.status).toBe(502);
    expect(visited).toEqual(["/v1/triage"]);
  });
});
