import { fileURLToPath } from "node:url";

import { defineConfig, devices } from "@playwright/test";

import { API, PLANTED_TOKEN, SITE } from "./tests/browser/places";

// The website as it is built for the host, and the API itself, both on this computer. Their ports
// are not those of `make web` and `make api`, so the tests never reach a server left running.
export default defineConfig({
  testDir: "tests/browser",
  forbidOnly: Boolean(process.env.CI),
  // A test that fails once has failed.
  retries: 0,
  reporter: process.env.CI ? [["github"], ["list"]] : "list",
  // For example `msedge`, to use an installed browser instead of Playwright's own.
  use: { baseURL: SITE, channel: process.env.PLAYWRIGHT_CHANNEL, trace: "off" },
  projects: [
    { name: "computer", use: { ...devices["Desktop Chrome"] } },
    {
      name: "phone",
      testMatch: "pages.spec.ts",
      use: { ...devices["Desktop Chrome"], viewport: { width: 360, height: 740 }, hasTouch: true },
    },
  ],
  webServer: [
    {
      name: "api",
      command: `uv run --locked uvicorn --app-dir src goldenhour_api.main:app --port ${new URL(API).port}`,
      cwd: "../api",
      url: `${API}/v1/health`,
      env: { UV_PROJECT_ENVIRONMENT: fileURLToPath(new URL("../.venv-api", import.meta.url)) },
      timeout: 120_000,
    },
    {
      name: "site",
      command: `pnpm build && pnpm start --port ${new URL(SITE).port}`,
      url: SITE,
      env: {
        GOLDENHOUR_API_ORIGIN: API,
        NEXT_TELEMETRY_DISABLED: "1",
        // Vercel would put a real one here, during the build too. None may come out again.
        VERCEL_OIDC_TOKEN: PLANTED_TOKEN,
      },
      timeout: 120_000,
    },
  ],
});
