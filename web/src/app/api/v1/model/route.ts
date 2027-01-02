import { modelCardSchema } from "@/api/schemas";
import { callApi } from "@/server/call-api";

export const dynamic = "force-dynamic";
export const maxDuration = 30;

/** Which model answers, and how good it is. */
export function GET(): Promise<Response> {
  return callApi("/v1/model", modelCardSchema);
}
