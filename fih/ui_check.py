"""Live browser acceptance using installed Chrome; no browser download required."""

import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from .storage import utcnow


def main():
    directory = Path("docs/forge/evidence")
    errors = []
    checks = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True, executable_path="/usr/bin/google-chrome", chromium_sandbox=True
        )
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto("http://127.0.0.1:8787")
        page.locator("#runtime-label").filter(has_text="Local runtime connected").wait_for()
        for name in [
            "Conversation",
            "Projects",
            "Knowledge",
            "Models",
            "Benchmarks",
            "Jobs",
            "Tools",
            "Settings",
        ]:
            page.get_by_role("button", name=name, exact=True).first.click()
            assert page.locator("#view").inner_text().strip()
            checks.append("navigate_" + name)
        original = page.request.get("http://127.0.0.1:8787/api/state").json()["settings"]
        try:
            styles = page.locator("section").filter(
                has=page.get_by_role("heading", name="Response style instructions", exact=True)
            )
            modified = original["styles"]["direct"] + "\nUI verification: favor concise wording."
            styles.locator("textarea").first.fill(modified)
            page.get_by_role("button", name="Save response styles", exact=True).click()
            page.get_by_text("Response styles saved.", exact=True).wait_for()
            page.reload()
            page.locator("section").filter(
                has=page.get_by_role("heading", name="Response style instructions", exact=True)
            ).locator("textarea").first.wait_for()
            expect(
                page.locator("section")
                .filter(has=page.get_by_role("heading", name="Response style instructions", exact=True))
                .locator("textarea")
                .first
            ).to_have_value(modified)
            checks.append("style_edit_persistence")
            page.get_by_label("Template name", exact=True).fill("FORGE browser verification")
            page.get_by_label("Template prompt", exact=True).fill("Reply with exactly: TEMPLATE_READY")
            page.get_by_role("button", name="Save template", exact=True).click()
            page.get_by_text("Template saved.", exact=True).wait_for()
            page.get_by_role("button", name="Conversation", exact=True).first.click()
            page.get_by_role("button", name="More generation options", exact=True).click()
            page.get_by_label("Saved prompt", exact=True).select_option("FORGE browser verification")
            assert page.locator("#prompt").input_value() == "Reply with exactly: TEMPLATE_READY"
            checks.append("saved_prompt_template")
            page.get_by_label("Temperature", exact=True).fill("0.4")
            page.get_by_label("Top-p", exact=True).fill("0.9")
            page.get_by_label("Seed", exact=True).fill("17")
            page.get_by_label("Maximum output tokens", exact=True).fill("64")
            page.get_by_label("Model", exact=True).select_option("forge-qwen35-4b:latest")
            before_ids = {
                c["id"] for c in page.request.get("http://127.0.0.1:8787/api/state").json()["conversations"]
            }
            page.locator("#send-button").click()
            expect(page.locator("#send-button")).to_have_text("Send", timeout=60000)
            expect(page.locator("#messages")).to_contain_text("TEMPLATE_READY")
            after = page.request.get("http://127.0.0.1:8787/api/state").json()
            cid = next(c["id"] for c in after["conversations"] if c["id"] not in before_ids)
            saved = page.request.get("http://127.0.0.1:8787/api/conversations/" + str(cid)).json()[
                "messages"
            ][-1]
            metadata = json.loads(saved["metadata_json"])
            assert metadata["status"] == "completed"
            assert {k: metadata["metrics"]["options"][k] for k in ["temperature", "top_p", "seed"]} == {
                "temperature": 0.4,
                "top_p": 0.9,
                "seed": 17,
            }
            assert "TEMPLATE_READY" in saved["content"]
            checks.append("sampling_controls_live_generation")
        finally:
            restored = page.request.post(
                "http://127.0.0.1:8787/api/settings",
                data={"styles": original["styles"], "templates": original.get("templates", {})},
            )
            assert restored.ok
        page.get_by_role("button", name="Conversation", exact=True).first.click()
        page.locator("#prompt").fill("Retain this unfinished draft.")
        page.get_by_role("button", name="Models", exact=True).first.click()
        page.get_by_role("button", name="Conversation", exact=True).first.click()
        assert page.locator("#prompt").input_value() == "Retain this unfinished draft."
        checks.append("draft_preserved")
        page.locator("#conversation-list button").filter(has_text="What is the CERES").first.click()
        source = page.locator(".citation-button").first
        source.wait_for()
        assert "[source:" in source.inner_text()
        source.click()
        page.locator("#modal-body").filter(has_text="37 days").wait_for()
        assert "37 days" in page.locator("#modal-body").inner_text()
        page.locator("#modal-close").click()
        checks.append("source_passage_opens")
        page.screenshot(path=str(directory / "interface-desktop.png"), full_page=True)
        page.get_by_role("button", name="Benchmarks", exact=True).first.click()
        assert page.locator("input[name=benchmark-model]:checked").count() == 4
        page.get_by_role("button", name="Inspect", exact=True).first.click()
        assert page.get_by_role("link", name="Download full evidence").count() == 1
        page.locator("#modal-close").click()
        checks.append("benchmark_raw_evidence")
        page.screenshot(path=str(directory / "interface-benchmarks.png"), full_page=True)
        page.get_by_role("button", name="Tools", exact=True).first.click()
        page.locator("#python-code").fill(
            "with open('demo.txt','w') as f: f.write('Offline local artifact')\nprint('UI_RUN_PASSED')"
        )
        page.locator("textarea.tool-editor").nth(1).fill("assert 19*7==133")
        page.get_by_role("button", name="Run code and tests", exact=True).click()
        page.locator("#python-output").filter(has_text="UI_RUN_PASSED").wait_for()
        assert '"exit_code": 0' in page.locator("#python-output").inner_text()
        with page.expect_download() as pending:
            page.get_by_role("button", name="Download demo.txt", exact=True).click()
        download = pending.value
        assert Path(download.path()).read_text() == "Offline local artifact"
        checks.append("sandbox_artifact_download")
        page.get_by_role("button", name="Conversation", exact=True).first.click()
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
        checks.append("mobile_no_overflow")
        page.screenshot(path=str(directory / "interface-mobile.png"), full_page=True)
        browser.close()
    result = {
        "observed_at": utcnow(),
        "checks": checks,
        "page_errors": errors,
        "passed": not errors,
        "browser": "installed Google Chrome, headless with browser sandbox enabled",
    }
    (directory / "interface-checks.json").write_text(json.dumps(result, indent=2))
    assert not errors, errors
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
