import { expect, test } from "@playwright/test";

import contract from "../../openapi.json" with { type: "json" };

import { API } from "./places";

// The call that the API's own contract gives as an example. It is invented.
const [call] = contract.components.schemas.Call.examples;

test("the contract in this folder is the API's current one", async ({ request }) => {
  const answer = await request.get(`${API}/v1/openapi.json`);
  // `pnpm contract:update`, then `pnpm contract`, when this fails.
  expect(contract).toEqual(await answer.json());
});

test("the website gives the API's own answer to a call", async ({ request }) => {
  const [direct, through] = await Promise.all([
    request.post(`${API}/v1/triage`, { data: call }),
    request.post("/api/v1/triage", { data: call }),
  ]);
  expect(direct.status()).toBe(200);
  expect(through.status()).toBe(200);
  expect(await through.json()).toEqual(await direct.json());
});

test("the website names the API's own model", async ({ request }) => {
  const [direct, through] = await Promise.all([
    request.get(`${API}/v1/model`),
    request.get("/api/v1/model"),
  ]);
  expect(through.status()).toBe(200);
  expect(await through.json()).toEqual(await direct.json());
});

test("a call that the API refuses comes back with what to correct", async ({ request }) => {
  const answer = await request.post("/api/v1/triage", { data: { ...call, speed_limit: 35 } });
  expect(answer.status()).toBe(422);
  expect(answer.headers()["content-type"]).toBe("application/problem+json");
  expect(await answer.json()).toMatchObject({
    status: 422,
    errors: [{ location: "body/speed_limit" }],
  });
});

test("the website opens the API's two routes and no other", async ({ request }) => {
  expect((await request.get("/api/v1/triage")).status()).toBe(405);
  expect((await request.post("/api/v1/model", { data: {} })).status()).toBe(405);
  for (const path of ["/api/v1/health", "/api/v1/openapi.json", "/api/v1/docs", "/api/v1/../v1"]) {
    expect((await request.get(path)).status(), path).toBe(404);
  }
});
