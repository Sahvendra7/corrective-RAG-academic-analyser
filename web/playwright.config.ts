import { defineConfig, devices } from "@playwright/test";

const SIZES = { phone: { width: 375, height: 812 }, tablet: { width: 768, height: 1024 }, desktop: { width: 1440, height: 900 } };

export default defineConfig({
  testDir: "tests",
  testMatch: "**/*.spec.ts",
  use: { baseURL: "http://127.0.0.1:3100" },
  projects: [
    // the feature specs assume the three-column desktop layout and full motion
    { name: "desktop", testIgnore: "a11y.spec.ts", use: { ...devices["Desktop Chrome"], viewport: SIZES.desktop } },
    // the quality bar (axe, keyboard) runs at every size, with and without motion
    ...Object.entries(SIZES).flatMap(([size, viewport]) =>
      (["no-preference", "reduce"] as const).map((reducedMotion) => ({
        name: `a11y-${size}-${reducedMotion === "reduce" ? "reduced" : "motion"}`,
        testMatch: "a11y.spec.ts",
        use: { ...devices["Desktop Chrome"], viewport, contextOptions: { reducedMotion } },
      })),
    ),
  ],
  webServer: {
    command: "npm run start -- -p 3100",
    url: "http://127.0.0.1:3100",
    reuseExistingServer: !process.env.CI,
  },
});
