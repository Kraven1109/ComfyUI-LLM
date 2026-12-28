import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

# Force UTF-8 on Windows
_stdout_reconfigure = getattr(sys.stdout, "reconfigure", None)
if callable(_stdout_reconfigure):
    _stdout_reconfigure(encoding="utf-8")

from playwright.async_api import async_playwright  # type: ignore[import-not-found]

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_jsonc(filepath: Path) -> dict:
    """Zero-dependency JSONC parser (strips comments and trailing commas)."""
    if not filepath.is_file():
        return {}
    try:
        text = filepath.read_text(encoding="utf-8", errors="replace")
        # Strip single-line comments
        text = re.sub(r"//.*", "", text)
        # Strip multi-line comments
        text = re.sub(r"/\*[\s\S]*?\*/", "", text)
        # Strip trailing commas
        text = re.sub(r",\s*([\]}])", r"\1", text)
        return json.loads(text)
    except Exception as e:
        print(f"[Warning] Failed parsing {filepath}: {e}")
        return {}


def resolve_test_config() -> tuple[str, Path]:
    """Resolves ComfyUI server URL and test workflow path (repo samples or developer host if present)."""
    server_url = os.environ.get("COMFYUI_SERVER_URL", "http://127.0.0.1:8188")

    # If developer host master workflow exists, use it; otherwise use repo sample workflow
    dev_host_wf = Path(r"D:\Apps\ComfyUI_portable\ComfyUI\user\default\workflows\llama\Chat_OneShot_llama_master.json")
    if dev_host_wf.is_file():
        wf_path = dev_host_wf
    else:
        wf_path = ROOT_DIR / "samples" / "Chat_OneShot_llm.json"

    return server_url, wf_path


async def run_llama_playwright_test():
    server_url, workflow_path = resolve_test_config()

    print(f"[Playwright] Target Server: '{server_url}'")
    print(f"[Playwright] Target Workflow: '{workflow_path}'")
    print("[Playwright] Launching Microsoft Edge to test ComfyUI-LLM workflow...")

    async with async_playwright() as p:
        try:
            browser = await p.chromium.launch(channel="msedge", headless=True)
        except Exception as e:
            print(f"[Playwright] Fallback launch: {e}")
            browser = await p.chromium.launch(headless=True)

        page = await browser.new_page(viewport={"width": 1920, "height": 1080})

        page.on("console", lambda msg: print(f"[Browser Console] {msg.type}: {msg.text}"))
        page.on("pageerror", lambda err: print(f"[Browser PageError] {err}"))

        try:
            await page.goto(server_url, wait_until="networkidle", timeout=15000)
            print("✔ Connected to ComfyUI Web Frontend!")
        except Exception as e:
            print(f"❌ Failed to connect to ComfyUI server at {server_url}: {e}")
            await browser.close()
            return False

        await page.wait_for_timeout(2000)

        # 1. Load the workflow
        print(f"[Playwright] Loading workflow into canvas: {workflow_path}")
        if not workflow_path.is_file():
            print(f"❌ Workflow file not found: {workflow_path}")
            await browser.close()
            return False

        wf_data = json.loads(workflow_path.read_text(encoding="utf-8"))
        await page.evaluate("(wf) => window.app.loadGraphData(wf)", wf_data)
        await page.wait_for_timeout(1500)

        # 2. Inspect all loaded nodes
        nodes_info = await page.evaluate("""() => {
            const nodes = window.app.graph._nodes || [];
            return nodes.map(n => ({
                id: n.id,
                type: n.type,
                title: n.title,
                mode: n.mode,
                widgets: (n.widgets || []).map(w => ({
                    name: w.name,
                    type: w.type,
                    value: w.value,
                    hidden: w.hidden
                }))
            }));
        }""")

        print(f"\n✔ Loaded {len(nodes_info)} nodes in graph:")
        for n in nodes_info:
            print(f"  • Node {n['id']}: [{n['type']}] '{n['title']}' (mode={n['mode']}, widgets={len(n['widgets'])})")

        # 3. Test Dynamic UI Reactivity on ComfyLLMServerConfig (or legacy ComfyLLamaServerConfig)
        print("\n=== Testing Dynamic UI Reactivity for Speculative Decoding ===")
        reactivity_test = await page.evaluate("""() => {
            const configNode = window.app.graph._nodes.find(n => n.type === "ComfyLLMServerConfig" || n.type === "ComfyLLamaServerConfig");
            if (!configNode) return { error: "ComfyLLMServerConfig not found" };

            const specTypeWidget = configNode.widgets.find(w => w.name === "spec_type");
            const specDraftNMaxWidget = configNode.widgets.find(w => w.name === "spec_draft_n_max");

            const results = {};

            // Test 1: spec_type = "none"
            specTypeWidget.value = "none";
            if (specTypeWidget.callback) specTypeWidget.callback("none");
            results.none_hidden = specDraftNMaxWidget ? specDraftNMaxWidget.hidden : null;

            // Test 2: spec_type = "draft-mtp"
            specTypeWidget.value = "draft-mtp";
            if (specTypeWidget.callback) specTypeWidget.callback("draft-mtp");
            results.mtp_hidden = specDraftNMaxWidget ? specDraftNMaxWidget.hidden : null;

            // Test 3: spec_type = "draft-dflash"
            specTypeWidget.value = "draft-dflash";
            if (specTypeWidget.callback) specTypeWidget.callback("draft-dflash");
            results.dflash_hidden = specDraftNMaxWidget ? specDraftNMaxWidget.hidden : null;

            return results;
        }""")
        print("Reactivity Test Results:", json.dumps(reactivity_test, indent=2))

        # Take initial canvas screenshot
        screenshot_before = ROOT_DIR / "_scratch" / "playwright_llama_ui_before.png"
        screenshot_before.parent.mkdir(parents=True, exist_ok=True)
        await page.screenshot(path=str(screenshot_before))
        print(f"✔ Saved canvas screenshot before queue: {screenshot_before}")

        # 4. Queue Prompt via UI
        print("\n[Playwright] Triggering Queue Prompt via UI...")
        queue_res = await page.evaluate("""async () => {
            try {
                const res = await window.app.queuePrompt(0);
                return { success: true, res: res };
            } catch (e) {
                return { success: false, error: String(e) };
            }
        }""")
        print("Queue Prompt Result:", queue_res)

        # 5. Wait for Execution to complete via UI polling
        print("[Playwright] Waiting for graph execution and text preview rendering...")
        start_wait = time.time()
        final_text = ""

        while time.time() - start_wait < 120:
            await page.wait_for_timeout(3000)
            status = await page.evaluate("""() => {
                const previewNode = window.app.graph._nodes.find(n => n.type === "ComfyLLMPreviewText" || n.type === "ComfyLLamaPreviewText");
                const textWidget = previewNode ? previewNode.widgets.find(w => w.name === "text" || w.name === "cached_text") : null;
                const textVal = textWidget ? String(textWidget.value) : "";

                return {
                    text: textVal,
                    hasText: textVal.length > 50 && !textVal.startsWith("Output will be rendered"),
                    running: (window.app.ui && window.app.ui.lastQueueSize > 0)
                };
            }""")

            print(
                f"  [Progress {time.time() - start_wait:.0f}s] text length: {len(status['text'])}, running: {status['running']}"
            )
            if status["hasText"]:
                final_text = status["text"]
                print("\n🎉 GENERATION COMPLETED AND DETECTED ON UI CANVAS!")
                break

        # Take final canvas screenshot
        screenshot_after = ROOT_DIR / "_scratch" / "playwright_llama_ui_after.png"
        await page.screenshot(path=str(screenshot_after))
        print(f"✔ Saved canvas screenshot after generation: {screenshot_after}")

        print("\n==================== PREVIEW TEXT CONTENT ====================")
        print(final_text)
        print("==============================================================")

        await browser.close()
        return True


if __name__ == "__main__":
    asyncio.run(run_llama_playwright_test())
