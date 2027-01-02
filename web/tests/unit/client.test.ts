import { expect, test, vi } from "vitest";

import { fetchModel } from "@/api/client";

const score = {
  year: 2000,
  estimate: 0.5,
  lower: 0.4,
  upper: 0.6,
  calibrated: true,
  chosen_on_this_year: false,
};
const card = {
  name: "invented",
  version: "invented",
  description: "Invented for this test.",
  training_years: [2000],
  calibration_years: [2001],
  pr_auc: { validation: score, test: score },
  data: { name: "a", publisher: "b", licence: "c", attribution: "d" },
};
const problem = {
  type: "about:blank",
  title: "Bad Gateway",
  status: 502,
  detail: "The model did not answer.",
  request_id: null,
  errors: [],
};

function reply(response: Response): void {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response));
}

test("the browser asks this website, never the API itself", async () => {
  reply(Response.json(card));
  expect(await fetchModel()).toEqual({ ok: true, data: card });
  expect(fetch).toHaveBeenCalledExactlyOnceWith("/api/v1/model", undefined);
});

test("a problem is handed over as it is", async () => {
  reply(Response.json(problem, { status: 502 }));
  expect(await fetchModel()).toEqual({ ok: false, problem });
});

test.each([
  ["a page of the host", () => new Response("<h1>Error</h1>", { status: 504 })],
  ["data of another shape", () => Response.json({ ...card, training_years: "2000" })],
])("%s is a failure without details", async (_, response) => {
  reply(response());
  expect(await fetchModel()).toEqual({ ok: false, problem: null });
});

test("no connection is a failure without details", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("fetch failed")));
  expect(await fetchModel()).toEqual({ ok: false, problem: null });
});
