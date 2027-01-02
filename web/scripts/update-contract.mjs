// Copies the contract of the API that runs on this computer (`make api`) into openapi.json.
// Then `pnpm contract` generates the types from it. CI fails when either one is out of date.
import { writeFile } from "node:fs/promises";

const response = await globalThis.fetch("http://127.0.0.1:8000/v1/openapi.json");
if (!response.ok) throw new Error(`the API answered ${String(response.status)}`);
/** @type {unknown} */
const contract = await response.json();
await writeFile(
  new URL("../openapi.json", import.meta.url),
  `${JSON.stringify(contract, null, 2)}\n`,
);
