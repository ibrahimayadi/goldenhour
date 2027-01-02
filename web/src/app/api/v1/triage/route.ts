import { triageSchema } from "@/api/schemas";
import { callApi } from "@/server/call-api";

export const maxDuration = 30;

/** The model's answer for one call. The website keeps nothing that is sent. */
export async function POST(request: Request): Promise<Response> {
  return callApi("/v1/triage", triageSchema, await request.text());
}
