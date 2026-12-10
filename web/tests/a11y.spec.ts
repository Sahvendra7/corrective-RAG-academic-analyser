import AxeBuilder from "@axe-core/playwright";
import { type Page, expect, test } from "@playwright/test";
import { answerStream, mockApi, note, session } from "./mock-api";

const wide = (page: Page) => (page.viewportSize()?.width ?? 0) >= 900;

async function noSeriousIssues(page: Page) {
  // axe reads colours mid-fade; let finite animations (sheets, note landing) settle first
  await page.waitForFunction(() =>
    document.getAnimations().every((a) => a.playState !== "running" || a.effect?.getTiming().iterations === Infinity),
  );
  const { violations } = await new AxeBuilder({ page }).analyze();
  const bad = violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(bad.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`)).toEqual([]);
}

const fixtures = () => ({
  sessions: [session("s1", "Attack success rates")],
  notes: [note("n9", "Substitution attack success rate", "Harmonic mean of insertion and deletion success.", { source_session_id: "s-new-2" })],
  decisions: { "m-answer": { status: "create" as const, reason: "new finding", note_id: "n9", label: null } },
  streams: [answerStream("It is the harmonic mean of the insertion and deletion success rates [1].", { memory: [{ id: "n9", title: "Substitution attack success rate" }] })],
});

test("empty chat has no serious accessibility issues", async ({ page }) => {
  await mockApi(page, fixtures());
  await page.goto("/");
  await expect(page.getByPlaceholder("Ask a question or a follow-up")).toBeVisible();
  await noSeriousIssues(page);
});

test("a finished answer has no serious accessibility issues", async ({ page }) => {
  await mockApi(page, fixtures());
  await page.goto("/");
  await page.getByPlaceholder("Ask a question or a follow-up").fill("How is it calculated?");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Added note “Substitution attack success rate”")).toBeVisible({ timeout: 10_000 });
  await expect(page.locator("#fx .band")).toHaveCount(0, { timeout: 5000 });
  await noSeriousIssues(page);
});

test("the notes panel has no serious accessibility issues", async ({ page }) => {
  await mockApi(page, fixtures());
  await page.goto("/");
  if (!wide(page)) await page.getByRole("button", { name: "Open notes" }).click();
  await page.getByRole("tab", { name: "All notes" }).last().click();
  await expect(page.getByRole("article", { name: "Substitution attack success rate" }).last()).toBeVisible();
  await noSeriousIssues(page);
});

/** The focused element, or the composer around it, shows a visible focus ring. */
const focusShows = (page: Page) =>
  page.evaluate(() => {
    const el = document.activeElement as HTMLElement | null;
    if (!el || el === document.body) return false;
    const shows = (e: Element) => {
      const s = getComputedStyle(e);
      return (s.outlineStyle !== "none" && parseFloat(s.outlineWidth) > 0) || s.boxShadow !== "none";
    };
    return shows(el) || [...document.querySelectorAll(":has(> :focus-visible)")].some(shows);
  });

test("keyboard walkthrough: ask, reach the new note, pin it and open its history", async ({ page }) => {
  test.skip(!wide(page), "the notes panel is a sheet below 900 px; the desktop sizes cover this path");
  await mockApi(page, fixtures());
  await page.goto("/");
  const composer = page.getByPlaceholder("Ask a question or a follow-up");
  await page.locator("body").click({ position: { x: 1, y: 1 } }); // start from the top of the page, not inside a field
  for (let i = 0; i < 40 && !(await composer.evaluate((el) => el === document.activeElement)); i++) {
    await page.keyboard.press("Tab");
    expect(await focusShows(page)).toBe(true);
  }
  await expect(composer).toBeFocused();
  await page.keyboard.type("How is it calculated?");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Added note “Substitution attack success rate”")).toBeVisible({ timeout: 10_000 });

  const card = page.getByRole("article", { name: "Substitution attack success rate" });
  const pin = card.getByRole("button", { name: "Pin" });
  for (let i = 0; i < 80 && !(await pin.evaluate((el) => el === document.activeElement)); i++) {
    await page.keyboard.press("Tab");
    expect(await focusShows(page)).toBe(true);
  }
  await expect(pin).toBeFocused();
  await page.keyboard.press("Space");
  await expect(pin).toHaveAttribute("aria-pressed", "true");

  const history = card.getByRole("button", { name: "History" });
  for (let i = 0; i < 10 && !(await history.evaluate((el) => el === document.activeElement)); i++) await page.keyboard.press("Tab");
  await expect(history).toBeFocused();
  expect(await focusShows(page)).toBe(true);
  await page.keyboard.press("Enter");
  await expect(card.getByText(/by the agent|No changes recorded yet/)).toBeVisible();
});
