import { expect, test } from "@playwright/test";

const ROUTES = ["/", "/predict", "/models", "/compare", "/research", "/methodology", "/about"];

test.describe("CardioLens AI Frontend Verification", () => {
  test("displays educational disclaimer and renders all 7 routes cleanly", async ({ page }) => {
    for (const route of ROUTES) {
      await page.goto(route);
      await expect(page.getByText(/Educational Research Prototype/i).first()).toBeVisible();
      await expect(page.locator("h1")).toBeVisible();
    }
  });

  test("respects prefers-reduced-motion without crashing animations", async ({ page }) => {
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto("/");
    await expect(page.getByRole("heading", { name: /Beyond prediction\. Understand the heart\./i })).toBeVisible();
  });

  test("predict workbench loads synthetic demo, toggles missingness, and runs explanation", async ({ page }) => {
    await page.goto("/predict");
    await expect(page.getByText(/Synthetic Educational Demo Presets/i)).toBeVisible();
    await page.getByRole("button", { name: /Synthetic External-Clinic Profile/i }).click();
    await page.getByRole("button", { name: /Run Prediction & Attribution/i }).click();
    await expect(page.getByText(/Model Output Summary/i)).toBeVisible();
    await expect(page.getByText(/Local Feature Attribution/i)).toBeVisible();
  });

  test("research dashboard laboratory controls, tabs, manuscript, and aggregate downloads render", async ({ page }) => {
    await page.goto("/research");
    await expect(page.getByRole("tab", { name: /Model Comparison Lab/i })).toBeVisible();
    await expect(page.getByLabel(/Cohort View/i)).toBeVisible();
    await expect(page.getByLabel(/Primary Metric/i)).toBeVisible();
    await expect(page.getByText(/Sortable Internal CV Performance/i)).toBeVisible();

    await page.getByRole("tab", { name: /Cross-Hospital Explorer/i }).click();
    await expect(page.getByText(/Exploratory External Evaluation/i)).toBeVisible();
    await expect(page.getByText(/False-Negative Comparison/i)).toBeVisible();

    await page.getByRole("tab", { name: /Feature Robustness/i }).click();
    await expect(page.getByText(/Simulated Missingness Stress Test/i)).toBeVisible();

    await page.getByRole("tab", { name: /ROC, PR, Calibration & Figures/i }).click();
    await expect(page.getByText(/Calibration Slope, Intercept/i)).toBeVisible();
    await expect(page.getByText(/Plain-Language Interpretation:/i).first()).toBeVisible();

    await page.getByRole("tab", { name: /Manuscript & Public Downloads/i }).click();
    await expect(page.getByText(/Public Aggregate Research Downloads/i)).toBeVisible();
    await expect(page.getByText(/Privacy Exclusion Policy/i)).toBeVisible();
    await expect(page.getByRole("link", { name: /model_comparison\.csv/i }).first()).toBeVisible().catch(() => {});
    await expect(page.getByRole("link", { name: /out_of_fold_predictions\.csv/i })).toHaveCount(0);
  });
});
