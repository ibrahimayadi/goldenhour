import { readdir, readFile } from "node:fs/promises";
import path from "node:path";

import { expect, test } from "@playwright/test";

import { sitePages } from "../../src/site/pages";

import { PLANTED_TOKEN } from "./places";

const BUILD = path.join(import.meta.dirname, "../../.next");

test("the built website holds no token", async () => {
  const files = await readdir(BUILD, { recursive: true, withFileTypes: true });
  const built = files
    .filter((file) => file.isFile())
    .map((file) => path.join(file.parentPath, file.name))
    // What is left of another build: it is not part of the website.
    .filter((file) => !/^(cache|dev)$/.test(path.relative(BUILD, file).split(path.sep)[0] ?? ""));
  expect(built.length).toBeGreaterThan(50);
  const holding = [];
  for (const file of built) {
    if ((await readFile(file)).includes(PLANTED_TOKEN)) holding.push(file);
  }
  expect(holding).toEqual([]);
});

test("no page, script or answer that a browser receives holds a token", async ({ page }) => {
  // Only addresses are kept, so that a failure does not print the token it found.
  const checks: Promise<{ url: string; holdsToken: boolean }>[] = [];
  page.on("response", (response) => {
    const check = async () => {
      // A redirect has no body.
      const body = await response.body().catch(() => Buffer.alloc(0));
      const headers = JSON.stringify(await response.allHeaders());
      const holdsToken = body.includes(PLANTED_TOKEN) || headers.includes(PLANTED_TOKEN);
      return { url: response.url(), holdsToken };
    };
    checks.push(check());
  });
  for (const { href } of [{ href: "/" }, ...sitePages]) {
    await page.goto(href, { waitUntil: "networkidle" });
  }
  const received = await Promise.all(checks);
  expect(received.length).toBeGreaterThan(20);
  const holding = received.filter(({ holdsToken }) => holdsToken).map(({ url }) => url);
  expect(holding).toEqual([]);
});
