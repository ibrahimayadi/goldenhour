import js from "@eslint/js";
import next from "@next/eslint-plugin-next";
import { defineConfig, globalIgnores } from "eslint/config";
import hooks from "eslint-plugin-react-hooks";
import tseslint from "typescript-eslint";

// The plugins are listed one by one instead of through `eslint-config-next`, which also brings
// plugins that do not support the current ESLint (ADR-0036).
export default defineConfig(
  globalIgnores([
    ".next/",
    "coverage/",
    "next-env.d.ts",
    "playwright-report/",
    "src/api/contract.ts",
    "test-results/",
  ]),
  js.configs.recommended,
  tseslint.configs.strictTypeChecked,
  tseslint.configs.stylisticTypeChecked,
  next.configs["core-web-vitals"],
  hooks.configs.flat["recommended-latest"],
  {
    languageOptions: {
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
    linterOptions: { reportUnusedDisableDirectives: "error" },
  },
);
