import * as z from "zod/mini";

import type { components } from "./contract";

// What the API may answer, checked when the answer arrives. Each schema must say the same as the type
// generated from the API's own contract: tests/unit/schemas.test.ts does not compile otherwise.
type Schemas = components["schemas"];

const scoreSchema = z.strictObject({
  year: z.int(),
  estimate: z.number(),
  lower: z.number(),
  upper: z.number(),
  calibrated: z.boolean(),
  chosen_on_this_year: z.boolean(),
}) satisfies z.ZodMiniType<Schemas["Score"]>;

export const modelCardSchema = z.strictObject({
  name: z.string(),
  version: z.string(),
  description: z.string(),
  training_years: z.array(z.int()),
  calibration_years: z.array(z.int()),
  pr_auc: z.strictObject({ validation: scoreSchema, test: scoreSchema }),
  data: z.strictObject({
    name: z.string(),
    publisher: z.string(),
    licence: z.string(),
    attribution: z.string(),
  }),
}) satisfies z.ZodMiniType<Schemas["ModelCard"]>;

export const triageSchema = z.strictObject({
  risk: z.number().check(z.gte(0), z.lte(1)),
  priority: z.enum(["P1", "P2", "P3"]),
  factors: z.array(
    z.strictObject({ feature: z.string(), label: z.string(), contribution: z.number() }),
  ),
  model_version: z.string(),
}) satisfies z.ZodMiniType<Schemas["Triage"]>;

// An error in the format of RFC 9457. Other fields than these are left out.
export const problemSchema = z.object({
  type: z.string(),
  title: z.string(),
  status: z.int(),
  detail: z.string(),
  request_id: z.nullable(z.string()),
  errors: z.array(z.object({ location: z.string(), detail: z.string() })),
}) satisfies z.ZodMiniType<Schemas["Problem"]>;

export type ModelCard = z.infer<typeof modelCardSchema>;
export type Triage = z.infer<typeof triageSchema>;
export type Problem = z.infer<typeof problemSchema>;
