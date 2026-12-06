import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { answerStream, mockApi, note } from "./mock-api";

/** Records the id of every flyer added to #fx; short flights can start and end between two polls. */
async function recordFlyers(page: Page) {
  await page.locator("#fx").waitFor({ state: "attached" });
  await page.evaluate(() => {
    const w = window as unknown as { __added: string[] };
    w.__added = [];
    new MutationObserver((rs) => rs.forEach((r) => r.addedNodes.forEach((n) => w.__added.push((n as HTMLElement).id)))).observe(
      document.getElementById("fx")!,
      { childList: true },
    );
  });
  return () => page.evaluate(() => (window as unknown as { __added: string[] }).__added);
}

test("hero stack has 5 bands with 40 outer facets each", async ({ page }) => {
  await mockApi(page);
  await page.goto("/");
  const bands = page.locator("[data-hero-stack] > .band");
  await expect(bands).toHaveCount(5);
  for (let i = 0; i < 5; i++) await expect(bands.nth(i).locator('.f[data-wall="outer"]')).toHaveCount(40);
});

test("stage rings follow node_update events", async ({ page }) => {
  await mockApi(page);
  await page.goto("/");
  await page.getByPlaceholder("Ask a question or a follow-up").fill("A question");
  await page.getByRole("button", { name: "Ask" }).click();
  const slots = page.getByTestId("stages").locator("[data-ring-slot]");
  await expect(slots).toHaveCount(4);
  for (let i = 0; i < 4; i++) await expect(slots.nth(i).locator(".band")).toHaveCount(1, { timeout: 5000 });
  // after the answer the stage rings fly home: four rings in the dock, ghosts in the slots
  await expect(page.locator("[data-dock] > .band")).toHaveCount(4, { timeout: 5000 });
  await expect(slots.first()).toHaveAttribute("data-ring", "ghost");
});

test("a saved note triggers a flight into the notes panel", async ({ page }) => {
  await mockApi(page, {
    notes: [note("n9", "Substitution attack success rate")],
    decisions: { "m-answer": { status: "create", reason: "new finding", note_id: "n9", label: null } },
  });
  await page.goto("/");
  await page.getByRole("tab", { name: "All notes" }).click();
  const added = await recordFlyers(page);
  await page.getByPlaceholder("Ask a question or a follow-up").fill("A question");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect.poll(added, { timeout: 10_000 }).toContain("ring-note");
  await expect(page.locator("#fx .band")).toHaveCount(0, { timeout: 5000 });
  await expect(page.getByRole("article", { name: "Substitution attack success rate" }).locator("[data-note-icon] .band")).toHaveCount(1);
});

test("a recalled note flies to its chip", async ({ page }) => {
  await mockApi(page, {
    notes: [note("n1", "Attacks on third-party APIs")],
    streams: [answerStream("An answer [1].", { memory: [{ id: "n1", title: "Attacks on third-party APIs" }] })],
  });
  await page.goto("/");
  await page.getByRole("tab", { name: "All notes" }).click();
  const added = await recordFlyers(page);
  await page.getByPlaceholder("Ask a question or a follow-up").fill("A follow-up");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect.poll(added, { timeout: 5000 }).toContain("ring-mem");
  await expect(page.locator("[data-recall-slot] .band")).toHaveCount(1, { timeout: 5000 });
});

test("reduced motion: no running animations", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await mockApi(page, {
    notes: [note("n9", "Substitution attack success rate")],
    decisions: { "m-answer": { status: "create", reason: "new finding", note_id: "n9", label: null } },
  });
  await page.goto("/");
  await page.getByPlaceholder("Ask a question or a follow-up").fill("A question");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByText("Added note “Substitution attack success rate”")).toBeVisible();
  await expect(page.locator("[data-dock] > .band")).toHaveCount(4);
  await expect(page.locator("#fx .band")).toHaveCount(0);
  await expect.poll(() => page.evaluate(() => document.getAnimations().length)).toBe(0);
});

test("flight timing matches the spec table", async ({ page }) => {
  await mockApi(page, { streamDelayMs: 2500 });
  await page.goto("/");
  await page.locator("#fx").waitFor({ state: "attached" });
  // record when each flyer is first posed and when it is removed, in page time
  await page.evaluate(() => {
    const w = window as unknown as { __flights: Record<string, { posed?: number; removed?: number }> };
    w.__flights = {};
    const fx = document.getElementById("fx")!;
    new MutationObserver((records) => {
      const now = performance.now();
      for (const r of records) {
        const el = r.target as HTMLElement;
        if (r.type === "attributes" && el.id && !el.style.transform.includes("-9999px")) (w.__flights[el.id] ??= {}).posed ??= now;
        r.removedNodes.forEach((n) => {
          const id = (n as HTMLElement).id;
          if (id) (w.__flights[id] ??= {}).removed = now;
        });
      }
    }).observe(fx, { attributes: true, attributeFilter: ["style"], childList: true, subtree: true });
  });
  await page.getByPlaceholder("Ask a question or a follow-up").fill("A question");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.locator("[data-dock] > .band")).toHaveCount(4, { timeout: 10_000 });
  const f = await page.evaluate(() => (window as unknown as { __flights: Record<string, { posed?: number; removed?: number }> }).__flights);
  const tol = 80;
  // chain launch: 33 ms apart
  for (let k = 1; k < 5; k++) expect(Math.abs(f[`ring-${k}`].posed! - f[`ring-${k - 1}`].posed! - 33)).toBeLessThan(tol);
  // settle: each ring lands 100 ms after the one before
  for (let k = 1; k < 5; k++) expect(Math.abs(f[`ring-${k}`].removed! - f[`ring-${k - 1}`].removed! - 100)).toBeLessThan(tol);
  // fold home: one 870 ms move
  expect(Math.abs(f["home-0"].removed! - f["home-0"].posed! - 870)).toBeLessThan(tol);
});
