import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { mockApi } from "./mock-api";

test.beforeEach(({ page }) => mockApi(page));

test("home shows the notebook shell", async ({ page }) => {
  await page.goto("/");
  await expect(page).toHaveTitle("Paper notebook");
  await expect(page.getByRole("button", { name: "New chat" })).toBeVisible();
});

test("home has no accessibility violations", async ({ page }) => {
  await page.goto("/");
  const { violations } = await new AxeBuilder({ page }).analyze();
  // spec quality bar: no serious or critical issues
  expect(violations.filter((v) => v.impact === "serious" || v.impact === "critical")).toEqual([]);
  expect(violations.map((v) => v.id)).toEqual([]);
});
