import { fileURLToPath } from "node:url";

import { defineConfig } from "vitest/config";

const here = (path: string) => fileURLToPath(new URL(path, import.meta.url));

export default defineConfig({
  resolve: {
    alias: {
      "@": here("./src"),
      // Next.js gives this name its meaning: the build fails when a browser file imports it.
      "server-only": here("./node_modules/server-only/empty.js"),
    },
  },
  test: {
    include: ["tests/unit/**/*.test.ts"],
    unstubEnvs: true,
    unstubGlobals: true,
    restoreMocks: true,
    coverage: {
      // The pages and components are tested in a real browser (tests/browser).
      include: ["src/api/**", "src/server/**", "src/app/api/**"],
      exclude: ["src/api/contract.ts"],
      reporter: ["text"],
      thresholds: { statements: 85, branches: 85, functions: 85, lines: 85 },
    },
  },
});
