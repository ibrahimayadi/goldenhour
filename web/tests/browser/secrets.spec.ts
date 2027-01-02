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
    // The tools' own notes, and what `make web` leaves. Neither is part of the website.
    .filter((file) => !/^(cache|dev)$/.test(path.relative(BUILD, file).split(path.sep)[0] ?? ""));
  expect(built.length).toBeGreaterThan(50);
  const holding = [];
  for (const file of built) {
    if ((await readFile(file)).includes(PLANTED_TOKEN)) holding.push(file);
  }
  expect(holding).toEqual([]);
});

test("no page, script or answer that a browser receives holds a token", async ({ page }) => {
  let received = 0;
  // Only addresses are kept, so that a failure does not print the token it found.
  const holding: string[] = [];
  // Every answer is read on its way, because a browser forgets some once it has used them.
  await page.route("**/*", async (route) => {
    const response = await route.fetch();
    const parts = [await response.body(), Buffer.from(JSON.stringify(response.headersArray()))];
    received += 1;
    if (parts.some((part) => part.includes(PLANTED_TOKEN))) holding.push(route.request().url());
    await route.fulfill({ response });
  });
  for (const { href } of [{ href: "/" }, ...sitePages]) {
    await page.goto(href, { waitUntil: "networkidle" });
  }
  expect(received).toBeGreaterThan(20);
  expect(holding).toEqual([]);
});
