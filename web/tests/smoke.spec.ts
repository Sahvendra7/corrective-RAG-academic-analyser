import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

test("home shows the notebook shell", async ({ page }) => {
  await page.goto("/");
  await expect(page).toHaveTitle("Paper notebook");
  await expect(page.getByRole("button", { name: "New chat" })).toBeVisible();
});

test("home has no accessibility violations", async ({ page }) => {
  await page.goto("/");
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations).toEqual([]);
});
