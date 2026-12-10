import { expect, test } from "@playwright/test";
import { answerStream, mockApi, note, session } from "./mock-api";
import type { NoteDecision } from "../lib/types";

const decision = (d: Partial<NoteDecision>): NoteDecision => ({ status: "skip", reason: null, note_id: null, label: null, ...d });

async function ask(page: import("@playwright/test").Page) {
  await page.getByPlaceholder("Ask a question or a follow-up").fill("How is the attack success rate computed?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByTestId("answer").last()).toBeVisible();
}

test("pending decision polls then shows the new note", async ({ page }) => {
  const api = await mockApi(page, {
    decisions: { "m-answer": [decision({ status: "pending" }), decision({ status: "create", note_id: "n9", reason: "new finding" })] },
  });
  await page.goto("/");
  await ask(page);
  await expect(page.getByText("Taking notes…")).toBeVisible();
  api.notes.push(note("n9", "Substitution attack success rate", "Harmonic mean of insertion and deletion success."));
  await expect(page.getByText("Added note “Substitution attack success rate”")).toBeVisible({ timeout: 6000 });
  await page.getByRole("tab", { name: "All notes" }).click();
  await expect(page.getByRole("complementary").getByText("Harmonic mean of insertion and deletion success.")).toBeVisible();
});

test("skip shows the reason", async ({ page }) => {
  await mockApi(page, { decisions: { "m-answer": decision({ status: "skip", reason: "already noted" }) } });
  await page.goto("/");
  await ask(page);
  await expect(page.getByText("No note: already noted")).toBeVisible();
});

test("failed shows Retry and retry posts", async ({ page }) => {
  const api = await mockApi(page, {
    decisions: { "m-answer": [decision({ status: "failed", reason: "model error", label: "model_error" }), decision({ status: "pending" })] },
  });
  await page.goto("/");
  await ask(page);
  await expect(page.getByText("Couldn't save a note")).toBeVisible();
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.getByText("Taking notes…")).toBeVisible();
  expect(api.calls.some((c) => c.method === "POST" && c.path === "/messages/m-answer/notes/retry")).toBe(true);
});

test("edit in place saves and marks the note as edited", async ({ page }) => {
  const api = await mockApi(page, { notes: [note("n1", "Attacks on third-party APIs", "Original body.")] });
  await page.goto("/");
  await page.getByRole("tab", { name: "All notes" }).click();
  const card = page.getByRole("article", { name: "Attacks on third-party APIs" });
  await card.getByRole("button", { name: "Edit" }).click();
  const box = card.getByRole("textbox", { name: "Note text" });
  await box.fill("Rewritten by me.");
  await box.press("ControlOrMeta+Enter");
  await expect(card.getByText("Rewritten by me.")).toBeVisible();
  await expect(card.getByText("Edited by you")).toBeVisible();
  expect(api.calls.some((c) => c.method === "PATCH" && c.path === "/notes/n1")).toBe(true);
});

test("delete shows Undo and Undo restores", async ({ page }) => {
  await mockApi(page, { notes: [note("n1", "Attacks on third-party APIs")] });
  await page.goto("/");
  await page.getByRole("tab", { name: "All notes" }).click();
  const panel = page.getByRole("complementary");
  await panel.getByRole("article", { name: "Attacks on third-party APIs" }).getByRole("button", { name: "Delete" }).click();
  await expect(page.getByText("Note deleted")).toBeVisible();
  await expect(panel.getByRole("article")).toHaveCount(0);
  await page.getByRole("button", { name: "Undo" }).click();
  await expect(panel.getByRole("article", { name: "Attacks on third-party APIs" })).toBeVisible();
});

test("note text with HTML renders literally", async ({ page }) => {
  await mockApi(page, { notes: [note("n1", "<b>bold</b> title", "<img src=x onerror=alert(1)>")] });
  await page.goto("/");
  await page.getByRole("tab", { name: "All notes" }).click();
  const panel = page.getByRole("complementary");
  await expect(panel.getByText("<img src=x onerror=alert(1)>")).toBeVisible();
  await expect(panel.locator("img")).toHaveCount(0);
  await expect(panel.locator("b", { hasText: "bold" })).toHaveCount(0);
});

test("export link points at the session", async ({ page }) => {
  await mockApi(page, { sessions: [session("s1", "Attack success rates")], notes: [note("n1", "A note", "Body.", { source_session_id: "s1" })] });
  await page.goto("/?chat=s1");
  const link = page.getByRole("link", { name: "Export notes as Markdown" });
  await expect(link).toHaveAttribute("href", "/api/notes/export.md?session_id=s1");
  await page.getByRole("tab", { name: "All notes" }).click();
  await expect(link).toHaveAttribute("href", "/api/notes/export.md");
});

test("history lists the note's events", async ({ page }) => {
  await mockApi(page, {
    notes: [note("n1", "Attacks on third-party APIs")],
    noteEvents: {
      n1: [
        { id: "e1", note_id: "n1", message_id: "m1", action: "create", reason: "new finding", actor: "agent", label: null, created_at: new Date().toISOString() },
        { id: "e2", note_id: "n1", message_id: "m1", action: "update", reason: "edited by you", actor: "user", label: null, created_at: new Date().toISOString() },
      ],
    },
  });
  await page.goto("/");
  await page.getByRole("tab", { name: "All notes" }).click();
  await page.getByRole("button", { name: "History" }).click();
  await expect(page.getByText("Created by the agent: new finding")).toBeVisible();
  await expect(page.getByText("Updated by you: edited by you")).toBeVisible();
});

test("a recalled note chip opens the note in the panel", async ({ page }) => {
  await mockApi(page, {
    notes: [note("n1", "Attacks on third-party APIs")],
    streams: [answerStream("An answer [1].", { memory: [{ id: "n1", title: "Attacks on third-party APIs" }] })],
  });
  await page.goto("/");
  await ask(page);
  await page.getByRole("button", { name: /Used your note/ }).click();
  await expect(page.getByRole("tab", { name: "All notes" })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("article", { name: "Attacks on third-party APIs" })).toHaveAttribute("data-highlight", "true");
});
