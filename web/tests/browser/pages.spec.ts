import { AxeBuilder } from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

import { sitePages } from "../../src/site/pages";

import { SITE } from "./places";

const NOTICE = "Research prototype, not for operational use.";
const MODEL = "**/api/v1/model";
const pages = [{ href: "/", name: "How serious is this collision?" }, ...sitePages];

async function expectAccessible(page: Page): Promise<void> {
  // Every rule that axe runs by default, its best practices included, and whatever the severity. Also
  // the size of what one presses, which WCAG 2.2 added and axe leaves off.
  const axe = new AxeBuilder({ page }).options({ rules: { "target-size": { enabled: true } } });
  const { violations, incomplete } = await axe.analyze();
  const named = (found: typeof violations) =>
    found.map(({ id, nodes }) => [id, nodes.map(({ target }) => target)]);
  expect(named(violations)).toEqual([]);
  // What axe could not decide by itself.
  expect(named(incomplete)).toEqual([]);
}

async function expectToFit(page: Page): Promise<void> {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(overflow, "pixels wider than the screen").toBe(0);
}

for (const colorScheme of ["light", "dark"] as const) {
  test.describe(`in ${colorScheme} mode`, () => {
    test.use({ colorScheme });

    for (const { href, name } of pages) {
      test(`${href} is accessible, fits the screen and keeps to itself`, async ({ page }) => {
        const complaints: string[] = [];
        const elsewhere: string[] = [];
        page.on("console", (message) => {
          if (["error", "warning"].includes(message.type())) complaints.push(message.text());
        });
        page.on("pageerror", (error) => complaints.push(error.message));
        page.on("request", (request) => {
          if (!request.url().startsWith(`${SITE}/`)) elsewhere.push(request.url());
        });
        await page.goto(href, { waitUntil: "networkidle" });
        await expect(page.getByRole("heading", { level: 1 })).toHaveText(name);
        await expect(page.getByText(NOTICE)).toBeInViewport();
        await expectAccessible(page);
        await expectToFit(page);
        expect(complaints).toEqual([]);
        expect(elsewhere).toEqual([]);
      });
    }

    test("the page for a wrong address is accessible, and says what to do", async ({ page }) => {
      const response = await page.goto("/nowhere");
      expect(response?.status()).toBe(404);
      await expect(page.getByRole("heading", { level: 1 })).toHaveText("No such page");
      await expect(page.getByText(NOTICE)).toBeInViewport();
      await expectAccessible(page);
      await expectToFit(page);
    });

    test("without an answer, the model's state is accessible and can be asked again", async ({
      page,
    }) => {
      await page.route(MODEL, (route) => route.abort());
      await page.goto("/triage");
      await expect(page.getByRole("status")).toHaveText(/did not answer/);
      await expectAccessible(page);
      await expectToFit(page);
      await page.unroute(MODEL);
      await page.getByRole("button", { name: "Try again" }).press("Enter");
      await expect(page.getByRole("status")).toBeFocused();
      await expect(page.getByRole("status")).toContainText("The model is ready.");
      await expect(page.getByRole("button", { name: "Try again" })).toBeHidden();
    });

    test("a page that fails says so, is accessible, and can be loaded again", async ({ page }) => {
      await page.addInitScript(() => {
        const lists = Intl.ListFormat.prototype;
        const working = Object.getOwnPropertyDescriptor(lists, "format") ?? {};
        lists.format = () => {
          throw new Error("planted failure");
        };
        window.addEventListener("repair", () => Object.defineProperty(lists, "format", working));
      });
      await page.goto("/triage");
      await expect(page.getByRole("heading", { level: 1 })).toHaveText("This page stopped working");
      await expect(page.getByText(NOTICE)).toBeInViewport();
      await expect(page.getByText("planted failure")).toBeHidden();
      await expectAccessible(page);
      await expectToFit(page);
      await page.evaluate(() => window.dispatchEvent(new Event("repair")));
      await page.getByRole("button", { name: "Load again" }).click();
      await expect(page.getByRole("status")).toContainText("The model is ready.");
    });
  });
}

test("the simulator's page says that the model starts, then which model it is", async ({
  page,
  request,
}) => {
  const card = (await (await request.get("/api/v1/model")).json()) as { version: string };
  let answer = (): void => undefined;
  const asked = new Promise<void>((resolve) => (answer = resolve));
  await page.route(MODEL, async (route) => {
    await asked;
    await route.continue();
  });
  await page.goto("/triage");
  await expect(page.getByRole("status")).toHaveText(/^Starting the model/);
  answer();
  await expect(page.getByRole("status")).toContainText(card.version);
});

test("the keyboard reaches the content, the menu and the signs, and shows where it is", async ({
  page,
}) => {
  await page.goto("/");
  await page.keyboard.press("Tab");
  const skip = page.getByRole("link", { name: "Skip to the content" });
  await expect(skip).toBeFocused();
  await expect(skip).toBeInViewport();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("main")).toBeFocused();
  for (const { name } of sitePages) {
    await page.keyboard.press("Tab");
    const sign = page.getByRole("main").getByRole("link", { name });
    await expect(sign).toBeFocused();
    await expect(sign).toHaveCSS("outline-style", "solid");
  }
  await page.getByRole("main").getByRole("link", { name: "Triage simulator" }).press("Enter");
  await expect(page).toHaveURL("/triage");
  const current = page.getByRole("navigation", { name: "Pages" }).locator("[aria-current=page]");
  await expect(current).toHaveText("Triage simulator");
});

test("every address has the security headers", async ({ request }) => {
  for (const path of ["/", "/triage", "/nowhere", "/api/v1/model"]) {
    const headers = (await request.get(path)).headers();
    expect(headers["content-security-policy"], path).toContain("connect-src 'self'");
    expect(headers["content-security-policy"], path).toContain("frame-ancestors 'none'");
    expect(headers["x-content-type-options"], path).toBe("nosniff");
    expect(headers["x-powered-by"], path).toBeUndefined();
  }
});
