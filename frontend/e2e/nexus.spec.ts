import { expect, test } from "@playwright/test";

function makeMinimalBlankPdf(): Buffer {
  const objects = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    "<< /Type /Pages /Kids [ 3 0 R ] /Count 1 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    "<< /Length 0 >>\nstream\n\nendstream",
  ];
  let out = "%PDF-1.4\n";
  const offsets = [0];
  objects.forEach((body, idx) => {
    offsets.push(Buffer.byteLength(out, "ascii"));
    out += `${idx + 1} 0 obj\n${body}\nendobj\n`;
  });
  const xrefPos = Buffer.byteLength(out, "ascii");
  out += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (let i = 1; i <= objects.length; i += 1) {
    out += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`;
  }
  out += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefPos}\n%%EOF\n`;
  return Buffer.from(out, "ascii");
}

test.describe.serial("Nexus AI E2E critical user journeys", () => {
  const runId = Date.now().toString(36);
  const adminEmail = `e2e-admin-${runId}@nexus.ex.com`;
  const viewerEmail = `e2e-viewer-${runId}@nexus.ex.com`;
  const password = "StrongE2EPassword!123";
  let invitationToken = "";

  test("registers, persists session across reload, logs out, rejects bad login, logs back in", async ({
    page,
  }) => {
    await page.goto("/register");
    await page.getByLabel("Full name").fill("E2E Admin");
    await page.getByLabel("Work email").fill(adminEmail);
    await page.getByLabel("Password").fill(password);
    await page.getByLabel(/Organization name/).fill("Alpha Tenant");
    await page.locator("form").getByRole("button", { name: "Create Account" }).click();

    await expect(page.getByRole("heading", { name: "Knowledge Workspace" })).toBeVisible();
    await expect(page.getByText("Alpha Tenant").first()).toBeVisible();

    // Session persists cleanly across full reload via HttpOnly cookie + session hint.
    await page.reload();
    await expect(page.getByRole("heading", { name: "Knowledge Workspace" })).toBeVisible();

    // Logout clears authenticated state and stays logged out on reload.
    await page.getByRole("button", { name: "Sign Out" }).click();
    await expect(page).toHaveURL(/\/login$/);
    await page.reload();
    await expect(page).toHaveURL(/\/login$/);

    // Invalid password renders error alert.
    await page.getByLabel("Work email").fill(adminEmail);
    await page.getByLabel("Password").fill("WrongPassword!999");
    await page.locator("form").getByRole("button", { name: "Sign In" }).click();
    await expect(page.getByRole("alert")).toBeVisible();

    // Valid login succeeds.
    await page.getByLabel("Password").fill(password);
    await page.locator("form").getByRole("button", { name: "Sign In" }).click();
    await expect(page.getByRole("heading", { name: "Knowledge Workspace" })).toBeVisible();
  });

  test("uploads document, polls to Ready, inspects details, asks Nexus with citations and insufficient evidence", async ({
    page,
  }) => {
    await page.goto("/login");
    await page.getByLabel("Work email").fill(adminEmail);
    await page.getByLabel("Password").fill(password);
    await page.locator("form").getByRole("button", { name: "Sign In" }).click();
    await expect(page.getByRole("heading", { name: "Knowledge Workspace" })).toBeVisible();

    // Upload a valid TXT document.
    await page.locator("#knowledge-file-input").setInputFiles({
      name: "warranty_policy.txt",
      mimeType: "text/plain",
      buffer: Buffer.from(
        "Enterprise Warranty Handbook\n\nThe standard warranty period is 24 months for all hardware.",
        "utf-8",
      ),
    });

    await expect(page.getByText(/Uploaded "warranty_policy.txt"/)).toBeVisible();
    const docRow = page.locator("li", { hasText: "warranty_policy.txt" });
    await expect(docRow).toBeVisible();
    await expect(docRow.getByText("Ready", { exact: true })).toBeVisible({ timeout: 15_000 });

    // Open document details dialog, inspect Chunks tab, verify safe download headers & no storage key leak.
    await docRow.getByRole("button", { name: "Details" }).click();
    const dialog = page.getByRole("dialog");
    await expect(dialog).toBeVisible();
    await expect(dialog.getByText("nomic-embed-text")).toBeVisible();
    await expect(dialog).not.toContainText("storage_key");
    const downloadPromise = page.waitForEvent("download");
    const dlResponsePromise = page.waitForResponse((res) =>
      res.url().includes("/download") && res.request().method() === "GET",
    );
    await dialog.getByRole("button", { name: "Download Original" }).click();
    const dlResponse = await dlResponsePromise;
    expect(dlResponse.status()).toBe(200);
    expect(dlResponse.headers()["x-content-type-options"]).toBe("nosniff");
    expect(dlResponse.headers()["content-disposition"]).toContain("attachment;");
    await downloadPromise;
    await dialog.getByRole("tab", { name: /Chunks/ }).click();
    await expect(dialog.getByText(/Active gen v1/)).toBeVisible();
    await expect(dialog.getByText(/24 months/).first()).toBeVisible();
    await dialog.getByRole("button", { name: "Close document details" }).click();

    // Grounded Ask Nexus streaming answer renders Verified Citations + clickable inline [C1] pill.
    const askInput = page.locator("#ask-nexus-input");
    await askInput.fill("What is the standard warranty period?");
    await askInput.press("Enter");
    await expect(page.getByText("Verified Citations")).toBeVisible();
    await expect(page.getByText(/24 months/).first()).toBeVisible();
    await expect(page.getByText(/do not guarantee semantic entailment/)).toBeVisible();

    // Click citation source button to open DocumentDetailDialog directly on Chunks tab.
    await page.getByRole("button", { name: /\[C1\].*warranty_policy\.txt/ }).click();
    const chunkDialog = page.getByRole("dialog");
    await expect(chunkDialog).toBeVisible();
    await expect(chunkDialog.getByText("Selected", { exact: true })).toBeVisible();
    await chunkDialog.getByRole("button", { name: "Close document details" }).click();

    // Unrelated query renders Insufficient Evidence badge.
    await askInput.fill("How do I bake sourdough bread on Mars?");
    await page.getByRole("button", { name: "Send" }).click();
    await expect(page.getByText("Insufficient Evidence")).toBeVisible();

    // Persistent conversation appears in sidebar, survives reload, supports feedback + rename.
    const sidebar = page.getByRole("complementary", { name: "Private conversations" });
    await expect(sidebar.getByText(/What is the standard warranty period/)).toBeVisible();
    const helpfulBtn = page.getByRole("button", { name: "Helpful", exact: true }).first();
    await expect(helpfulBtn).toBeVisible();
    await helpfulBtn.click();
    await expect(helpfulBtn).toHaveAttribute("aria-pressed", "true");

    await page.reload();
    await expect(sidebar.getByText(/What is the standard warranty period/)).toBeVisible();
    await sidebar.getByRole("button", { name: /What is the standard warranty period/ }).first().click();
    await expect(page.getByRole("button", { name: "Helpful", exact: true }).first()).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    // Rename conversation inline.
    await sidebar.getByRole("button", { name: /Rename conversation/ }).first().click();
    const renameInput = sidebar.getByRole("textbox", { name: "Rename conversation" });
    await renameInput.fill("Warranty Q&A Thread");
    await renameInput.press("Enter");
    await expect(sidebar.getByText("Warranty Q&A Thread")).toBeVisible();
  });

  test("handles failed PDF retry, document deletion, error states, and org tenant isolation", async ({
    page,
  }) => {
    await page.goto("/login");
    await page.getByLabel("Work email").fill(adminEmail);
    await page.getByLabel("Password").fill(password);
    await page.locator("form").getByRole("button", { name: "Sign In" }).click();
    await expect(page.getByText("warranty_policy.txt", { exact: true })).toBeVisible();

    // Blank/image-only PDF triggers permanent failure -> shows Retry button.
    await page.locator("#knowledge-file-input").setInputFiles({
      name: "scanned_blank.pdf",
      mimeType: "application/pdf",
      buffer: makeMinimalBlankPdf(),
    });
    const failedItem = page.locator("li", { hasText: "scanned_blank.pdf" });
    await expect(failedItem).toBeVisible();
    await expect(failedItem.getByText("Failed", { exact: true })).toBeVisible({ timeout: 15_000 });
    await expect(failedItem.getByRole("button", { name: "Retry" })).toBeVisible();

    // Retry re-queues document.
    await failedItem.getByRole("button", { name: "Retry" }).click();
    await expect(page.getByText(/Queued retry for "scanned_blank.pdf"/)).toBeVisible();

    // Delete scanned_blank.pdf via confirmation alertdialog.
    await failedItem.getByRole("button", { name: "Delete" }).click();
    const confirm = page.getByRole("alertdialog");
    await expect(confirm).toBeVisible();
    await confirm.getByRole("button", { name: "Delete Document" }).click();
    await expect(page.getByText(/Deleted "scanned_blank.pdf"/)).toBeVisible();
    await expect(page.locator("li", { hasText: "scanned_blank.pdf" })).toHaveCount(0);

    // Create Org B and verify tenant isolation (Alpha Tenant doc absent in Beta Tenant).
    await page.locator("#new-org-name").fill("Beta Tenant");
    await page.locator("form").filter({ has: page.locator("#new-org-name") }).getByRole("button", { name: "Create", exact: true }).click();
    await expect(page.getByText("No documents in this organization yet")).toBeVisible();
    await expect(page.getByText("warranty_policy.txt")).toHaveCount(0);
    await expect(page.getByText("Warranty Q&A Thread")).toHaveCount(0);
    await expect(
      page.getByRole("complementary", { name: "Private conversations" }).getByText(/No saved conversations yet/),
    ).toBeVisible();

    // Error state: mock 429 rate_limit_exceeded on /rag/ask/stream.
    await page.route("**/api/v1/organizations/*/rag/ask/stream", async (route) => {
      await route.fulfill({
        status: 429,
        headers: { "Content-Type": "application/json", "Retry-After": "12" },
        body: JSON.stringify({
          error: {
            code: "rate_limit_exceeded",
            message: "Too many requests.",
            request_id: "e2e-req-429",
            details: { retry_after_seconds: 12 },
          },
        }),
      });
    });
    await page.locator("#ask-nexus-input").fill("Trigger rate limit test");
    await page.getByRole("button", { name: "Send" }).click();
    await expect(page.getByRole("alert").filter({ hasText: /Rate limit reached.*12s/ })).toBeVisible();
    await expect(page.getByText("Request ID: e2e-req-429")).toBeVisible();
    await page.unroute("**/api/v1/organizations/*/rag/ask/stream");

    // Error state: mock 503 ollama_unreachable on /rag/ask/stream.
    await page.route("**/api/v1/organizations/*/rag/ask/stream", async (route) => {
      await route.fulfill({
        status: 503,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          error: {
            code: "ollama_unreachable",
            message: "AI runtime is currently unavailable.",
            request_id: "e2e-req-503",
          },
        }),
      });
    });
    await page.locator("#ask-nexus-input").fill("Trigger ollama offline test");
    await page.getByRole("button", { name: "Send" }).click();
    await expect(
      page.getByRole("alert").filter({ hasText: /Ollama.*unavailable/i }),
    ).toBeVisible();
    await page.unroute("**/api/v1/organizations/*/rag/ask/stream");

    // Switch back to Alpha Tenant -> original document reappears.
    const alphaOpt = await page
      .locator("#org-selector option")
      .filter({ hasText: "Alpha Tenant" })
      .first()
      .getAttribute("value");
    expect(alphaOpt).toBeTruthy();
    await page.locator("#org-selector").selectOption(alphaOpt!);
    await expect(page.getByText("warranty_policy.txt", { exact: true })).toBeVisible();

    // Streaming cancellation: slow SSE stream shows unverified draft and Stop aborts cleanly.
    await page.route("**/api/v1/organizations/*/rag/ask/stream", async (route) => {
      await new Promise((resolve) => setTimeout(resolve, 1500));
      try {
        await route.fulfill({
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
          body: 'event: delta\ndata: {"text":"Should not win"}\n\n',
        });
      } catch {
        // Expected when Playwright aborts the cancelled request.
      }
    });
    await page.locator("#ask-nexus-input").fill("Test cancel stream");
    await page.getByRole("button", { name: "Send" }).click();
    await expect(page.getByRole("button", { name: "Stop" })).toBeVisible();
    await page.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("Stopped — unverified draft")).toBeVisible();
    await page.unroute("**/api/v1/organizations/*/rag/ask/stream");

    // Invite Viewer user and capture dev token.
    await page.getByPlaceholder("colleague@company.com").fill(viewerEmail);
    await page.getByLabel("Invited member role").selectOption("viewer");
    await page.getByRole("button", { name: "Invite", exact: true }).click();
    const tokenEl = page
      .getByText("Development-only invitation token (shown once):")
      .locator("..")
      .locator("p.font-mono");
    await expect(tokenEl).toBeVisible();
    invitationToken = (await tokenEl.textContent())?.trim() ?? "";
    expect(invitationToken.length).toBeGreaterThan(16);
  });

  test("enforces viewer RBAC restrictions after consent-based invitation acceptance", async ({
    page,
  }) => {
    await page.goto("/register");
    await page.getByLabel("Full name").fill("E2E Viewer");
    await page.getByLabel("Work email").fill(viewerEmail);
    await page.getByLabel("Password").fill(password);
    await page.locator("form").getByRole("button", { name: "Create Account" }).click();
    await expect(page.getByText(/Organization Workspace/i)).toBeVisible();

    // Accept the pending invitation via the explicit consent token form.
    await page.getByLabel("Invitation token").fill(invitationToken);
    await page.getByRole("button", { name: "Accept", exact: true }).click();
    await expect(page.getByText("Alpha Tenant").first()).toBeVisible();

    // Switch to Alpha Tenant if not already active.
    const viewerOrgSelect = page.locator("#org-selector");
    await expect(viewerOrgSelect).toBeVisible();
    const viewerAlphaOpt = await viewerOrgSelect
      .locator("option")
      .filter({ hasText: "Alpha Tenant" })
      .first()
      .getAttribute("value");
    expect(viewerAlphaOpt).toBeTruthy();
    await viewerOrgSelect.selectOption(viewerAlphaOpt!);

    await expect(page.getByText("warranty_policy.txt", { exact: true })).toBeVisible();
    await expect(page.getByText(/Read-only access \(viewer\)/)).toBeVisible();
    await expect(page.locator("#knowledge-file-input")).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Delete" })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Retry" })).toHaveCount(0);
    // Viewer can still query Ask Nexus, and admin's private conversation is NOT visible.
    await expect(page.locator("#ask-nexus-input")).toBeVisible();
    await expect(page.getByText("Warranty Q&A Thread")).toHaveCount(0);
    await expect(
      page.getByRole("complementary", { name: "Private conversations" }).getByText(/No saved conversations yet/),
    ).toBeVisible();
  });

  test("pauses document polling when browser tab is hidden and resumes when visible", async ({
    page,
  }) => {
    await page.goto("/login");
    await page.getByLabel("Work email").fill(adminEmail);
    await page.getByLabel("Password").fill(password);
    await page.locator("form").getByRole("button", { name: "Sign In" }).click();
    await expect(page.getByRole("heading", { name: "Knowledge Workspace" })).toBeVisible();

    let pollCount = 0;
    await page.route("**/api/v1/organizations/*/documents?*", async (route) => {
      pollCount += 1;
      await route.fulfill({
        status: 200,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          items: [
            {
              id: "11111111-1111-4111-8111-111111111111",
              organization_id: "22222222-2222-4222-8222-222222222222",
              uploaded_by_user_id: null,
              original_filename: "slow_ingest.txt",
              file_extension: "txt",
              mime_type: "text/plain",
              size_bytes: 120,
              content_hash: "a".repeat(64),
              status: "processing",
              chunk_count: 0,
              embedding_model: null,
              error_code: null,
              error_message: null,
              created_at: new Date().toISOString(),
              updated_at: new Date().toISOString(),
              processed_at: null,
            },
          ],
          total: 1,
          limit: 10,
          offset: 0,
        }),
      });
    });

    await page.getByRole("button", { name: "Refresh Docs" }).click();
    await expect(page.getByText("Live status updates")).toBeVisible();

    // Hide the tab and verify polling pauses immediately with zero extra background requests.
    await page.evaluate(() => {
      Object.defineProperty(document, "visibilityState", {
        configurable: true,
        get: () => "hidden",
      });
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await expect(page.getByText("Updates paused")).toBeVisible();
    const countWhenHidden = pollCount;
    await page.waitForTimeout(4000);
    expect(pollCount).toBe(countWhenHidden);

    // Show the tab again and verify polling resumes immediately.
    await page.evaluate(() => {
      Object.defineProperty(document, "visibilityState", {
        configurable: true,
        get: () => "visible",
      });
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await expect(page.getByText("Live status updates")).toBeVisible();
    await expect.poll(() => pollCount).toBeGreaterThan(countWhenHidden);
  });

  test("emits security headers and production build CSP", async ({ page, request }) => {
    const docResponse = await page.goto("/login");
    expect(docResponse).not.toBeNull();
    const headers = docResponse!.headers();
    expect(headers["x-content-type-options"]).toBe("nosniff");
    expect(headers["x-frame-options"]).toBe("DENY");
    expect(headers["referrer-policy"]).toBe("strict-origin-when-cross-origin");

    const apiResponse = await request.get("/api/v1/health/ready");
    expect(apiResponse.status()).toBe(200);
    const apiHeaders = apiResponse.headers();
    expect(apiHeaders["x-content-type-options"]).toBe("nosniff");
    expect(apiHeaders["x-frame-options"]).toBe("DENY");
    expect(apiHeaders["cache-control"]).toBe("no-store");
    expect(apiHeaders["x-request-id"]).toBeTruthy();

    if (process.env.E2E_EXPECT_PROD_CSP === "1") {
      const cspContent = await page
        .locator('meta[http-equiv="Content-Security-Policy"]')
        .getAttribute("content");
      expect(cspContent).toBeTruthy();
      expect(cspContent).toContain("default-src 'self'");
      expect(cspContent).toContain("script-src 'self'");
      expect(cspContent).toContain("object-src 'none'");
    }
  });
});
