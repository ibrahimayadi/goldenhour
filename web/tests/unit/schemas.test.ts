import { expect, expectTypeOf, test } from "vitest";

import contract from "../../openapi.json";

import type { components } from "@/api/contract";
import { type ModelCard, type Problem, type Triage, triageSchema } from "@/api/schemas";

type Schemas = components["schemas"];

// TypeScript checks this one (`pnpm types`): a field or a value more or less does not compile.
test("the checks of the API's answers say the same as its contract", () => {
  expectTypeOf<ModelCard>().toEqualTypeOf<Schemas["ModelCard"]>();
  expectTypeOf<Triage>().toEqualTypeOf<Schemas["Triage"]>();
  expectTypeOf<Problem>().toEqualTypeOf<Schemas["Problem"]>();
});

test("the check of a risk accepts the contract's own limits and no more", () => {
  const { minimum, maximum } = contract.components.schemas.Triage.properties.risk;
  const answer = { priority: "P1", factors: [], model_version: "invented" };
  const accepts = (risk: number) => triageSchema.safeParse({ ...answer, risk }).success;
  expect([minimum - 0.01, minimum, maximum, maximum + 0.01].map(accepts)).toEqual([
    false,
    true,
    true,
    false,
  ]);
});
