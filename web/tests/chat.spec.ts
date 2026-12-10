import { expect, test } from "@playwright/test";
import { answerStream, mockApi, result, session } from "./mock-api";

const STAGES = ["Searching papers", "Checking relevance", "Writing answer", "Checking claims"];

test("sends a question and shows stages then the answer", async ({ page }) => {
  await mockApi(page, { streamDelayMs: 300 });
  await page.goto("/");
  await expect(page.getByText("Ask about any of the 480 indexed papers.", { exact: false })).toBeVisible();
  await page.getByPlaceholder("Ask a question or a follow-up").fill("How is the attack success rate computed?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page).toHaveURL(/\?chat=s-new-1/);
  const stages = page.getByTestId("stages").locator("[data-stage]");
  await expect(stages).toHaveText(STAGES);
  await expect(stages.nth(3)).toHaveAttribute("data-state", "done");
  const answer = page.getByTestId("answer").last();
  await expect(answer).toContainText("An answer");
  await expect(answer).toHaveCSS("font-family", /Newsreader/);
  await expect(answer.getByRole("button", { name: "Source 1" })).toBeVisible();
});

test("follow-up shows the rewritten question", async ({ page }) => {
  await mockApi(page, {
    sessions: [session("s1", "Attack success rates")],
    messages: {
      s1: [
        { id: "u0", session_id: "s1", role: "user", content: "What attacks are studied?", standalone_query: null, result: null, created_at: new Date().toISOString() },
        { id: "a0", session_id: "s1", role: "assistant", content: "Insertion and deletion [1].", standalone_query: null, result: result("Insertion and deletion [1]."), created_at: new Date().toISOString() },
      ],
    },
    streams: [answerStream("It is a harmonic mean [1].", { rewritten: "How is the attack success rate of substitution attacks calculated?", messageId: "a1" })],
  });
  await page.goto("/?chat=s1");
  await expect(page.getByText("Insertion and deletion")).toBeVisible();
  await page.getByPlaceholder("Ask a question or a follow-up").fill("how is it calculated?");
  await page.keyboard.press("Enter");
  await expect(page.getByText("How is the attack success rate of substitution attacks calculated?")).toBeVisible();
  await expect(page.getByText("It is a harmonic mean")).toBeVisible();
});

test("chats are grouped by day and can be renamed and deleted", async ({ page }) => {
  await mockApi(page, { sessions: [session("s1", "Attack success rates"), session("s2", "Cognitive flow", 1)] });
  await page.goto("/");
  const chats = page.getByRole("navigation", { name: "Chats" });
  await expect(chats.getByText("Today")).toBeVisible();
  await expect(chats.getByText("Yesterday")).toBeVisible();

  await chats.getByRole("button", { name: "Options for Attack success rates" }).click();
  await page.getByRole("menuitem", { name: "Rename" }).click();
  const title = page.getByRole("textbox", { name: "Chat title" });
  await title.fill("ASR formula");
  await page.getByRole("button", { name: "Save" }).click();
  await expect(chats.getByRole("link", { name: "ASR formula" })).toBeVisible();

  await chats.getByRole("button", { name: "Options for Cognitive flow" }).click();
  await page.getByRole("menuitem", { name: "Delete" }).click();
  await expect(page.getByRole("dialog")).toContainText("Delete “Cognitive flow”?");
  await page.getByRole("button", { name: "Delete chat" }).click();
  await expect(chats.getByRole("link", { name: "Cognitive flow" })).toHaveCount(0);
});

test("composer is disabled while streaming", async ({ page }) => {
  await mockApi(page, { streamDelayMs: 800 });
  await page.goto("/");
  const input = page.getByPlaceholder("Ask a question or a follow-up");
  await input.fill("A question");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(input).toBeDisabled();
  await expect(page.getByRole("button", { name: "Ask" })).toBeDisabled();
  await expect(input).toBeEnabled({ timeout: 5000 });
});

test("cmd+k finds a chat by title", async ({ page }) => {
  await mockApi(page, { sessions: [session("s1", "Attack success rates"), session("s2", "Cognitive flow")] });
  await page.goto("/");
  await expect(page.getByRole("link", { name: "Cognitive flow" })).toBeVisible();
  await page.keyboard.press("ControlOrMeta+k");
  await page.getByPlaceholder("Search chats and notes").fill("cognitive");
  await page.getByRole("option", { name: "Cognitive flow" }).click();
  await expect(page).toHaveURL(/\?chat=s2/);
});

test("under 900px the chat fills the screen and chats open as a sheet", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 800 });
  await mockApi(page, { sessions: [session("s1", "Attack success rates")] });
  await page.goto("/");
  await expect(page.getByRole("navigation", { name: "Chats" })).toBeHidden();
  const composer = page.getByPlaceholder("Ask a question or a follow-up");
  const box = await composer.boundingBox();
  expect(box!.width).toBeGreaterThan(200);
  await page.getByRole("button", { name: "Open chats" }).click();
  const sheet = page.getByRole("dialog");
  await sheet.getByRole("link", { name: "Attack success rates" }).click();
  await expect(page).toHaveURL(/\?chat=s1/);
  await expect(sheet).toBeHidden();
});

test("an error event shows the message and Try again", async ({ page }) => {
  await mockApi(page, {
    streams: [
      [
        { event: "memory_used", notes: [], request_id: "r" },
        { event: "error", code: "timeout", message: "The pipeline did not finish in time." },
        { event: "done", request_id: "r" },
      ],
      answerStream("Second time lucky [1]."),
    ],
  });
  await page.goto("/");
  await page.getByPlaceholder("Ask a question or a follow-up").fill("A question");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByRole("main").getByRole("alert")).toContainText("The pipeline did not finish in time.");
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByText("Second time lucky")).toBeVisible();
});

test("a citation number beyond the evidence list renders as plain text", async ({ page }) => {
  await mockApi(page, { streams: [answerStream("Known [1] and unknown [7].")] });
  await page.goto("/");
  await page.getByPlaceholder("Ask a question or a follow-up").fill("A question");
  await page.getByRole("button", { name: "Ask" }).click();
  const answer = page.getByTestId("answer").last();
  await expect(answer).toContainText("unknown [7]");
  await expect(answer.getByRole("button", { name: "Source 7" })).toHaveCount(0);
  await expect(answer.getByRole("button", { name: "Source 1" })).toBeVisible();
});

test("citation chip shows its passage on hover and focus", async ({ page }) => {
  await mockApi(page);
  await page.goto("/");
  await page.getByPlaceholder("Ask a question or a follow-up").fill("A question");
  await page.getByRole("button", { name: "Ask" }).click();
  const chip = page.getByTestId("answer").last().getByRole("button", { name: "Source 1" });
  await chip.hover();
  const passage = page.getByText("The attack success rate is the harmonic mean");
  await expect(passage).toBeVisible();
  await expect(page.getByText("Evaluation, p. 6", { exact: true })).toBeVisible();
  await page.mouse.move(0, 0);
  await expect(passage).toBeHidden();
  await chip.focus();
  await expect(passage).toBeVisible();
});

test("the answer shows before its claim check finishes", async ({ page }) => {
  // the stream stops after the draft, as when the check outlives the connection
  const events = answerStream("A draft answer [1].");
  await mockApi(page, {
    streams: [[...events.slice(0, events.findIndex((e) => e.event === "answer_draft") + 1), { event: "error", code: "timeout", message: "The pipeline did not finish in time." }]],
  });
  await page.goto("/");
  await page.getByPlaceholder("Ask a question or a follow-up").fill("A question");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByTestId("answer")).toContainText("A draft answer");
  await expect(page.getByText("The claim check did not finish, so this answer is unchecked.")).toBeVisible();
});

test("a failed claim check is shown under the answer", async ({ page }) => {
  const events = answerStream("A shaky answer [1].").map((e) => (e.event === "result" ? { ...e, grounding: { unsupported_claims: ["It is shaky."] } } : e));
  await mockApi(page, { streams: [events] });
  await page.goto("/");
  await page.getByPlaceholder("Ask a question or a follow-up").fill("A question");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByRole("note", { name: "Claim check" })).toContainText("It is shaky.");
  await expect(page.getByText("Checking claims. This answer may change.")).toHaveCount(0);
});

test("markdown and formulas are formatted; HTML, links and images are not", async ({ page }) => {
  const text = ["**Modes [1]**", "", "*   **Trust:** an *attack* on `a*b*c`", "- second", "", "Let $G_{t^*}$ be <b>sets</b>, 2 * 3 * 4.", "", "$$", "x^2", "$$", "", "[click](https://evil.example) [bad](#cite-9) ![pic](https://evil.example/p.png)"].join("\n");
  await mockApi(page, { streams: [answerStream(text)] });
  await page.goto("/");
  await page.getByPlaceholder("Ask a question or a follow-up").fill("A question");
  await page.getByRole("button", { name: "Ask" }).click();
  const answer = page.getByTestId("answer").last();
  await expect(answer.locator("strong")).toHaveText(["Modes 1", "Trust:"]);
  await expect(answer.locator("strong").getByRole("button", { name: "Source 1" })).toBeVisible();
  await expect(answer.getByRole("listitem")).toHaveText(["Trust: an attack on a*b*c", "second"]);
  await expect(answer.locator("em")).toHaveText(["attack"]);
  await expect(answer.locator(".katex")).toHaveCount(2);
  await expect(answer.locator(".katex-display")).toHaveCount(1);
  await expect(answer).toContainText("be <b>sets</b>, 2 * 3 * 4.");
  await expect(answer.locator("a, img, b")).toHaveCount(0);
  await expect(answer).toContainText("click bad");
});
