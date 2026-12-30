set dotenv-load := false

# Default shell per OS - just picks windows-shell automatically when os() == "windows"
set shell := ["bash", "-cu"]
set windows-shell := ["pwsh", "-NoLogo", "-NoProfile", "-Command"]

default:
    just --list

# 🚀 Universal Python & CLI runner (delegates to SoT wrappers) 🚀
[windows]
py *args:
    powershell -ExecutionPolicy Bypass -File ./run.ps1 py {{args}}

[unix]
py *args:
    ./run.sh py {{args}}

[windows]
run *args:
    powershell -ExecutionPolicy Bypass -File ./run.ps1 run {{args}}

[unix]
run *args:
    ./run.sh run {{args}}

[windows]
sync *args:
    powershell -ExecutionPolicy Bypass -File ./run.ps1 sync {{args}}

[unix]
sync *args:
    ./run.sh sync {{args}}

sync-all:
    just sync --all-extras --all-groups

# 🧠 ComfyUI-LLM Probes, Traces & UI Testing 🧠
test-ui:
    just py scripts/playwright_test_llm_ui.py

probe-ui:
    just py .agents/skills/comfyui-frontend-debug/scripts/playwright_comfy_probe.py

traces *args:
    just py scripts/inspect_traces.py {{args}}

# 🧪 Quality Control & Testing 🧪
[windows]
test *args:
    powershell -ExecutionPolicy Bypass -File ./run.ps1 test {{args}}

[unix]
test *args:
    ./run.sh test {{args}}

[windows]
lint:
    powershell -ExecutionPolicy Bypass -File ./run.ps1 lint

[unix]
lint:
    ./run.sh lint

[windows]
fix:
    powershell -ExecutionPolicy Bypass -File ./run.ps1 fix

[unix]
fix:
    ./run.sh fix

[windows]
format:
    powershell -ExecutionPolicy Bypass -File ./run.ps1 format

[unix]
format:
    ./run.sh format

[windows]
format-check:
    powershell -ExecutionPolicy Bypass -File ./run.ps1 format-check

[unix]
format-check:
    ./run.sh format-check

[windows]
typecheck:
    powershell -ExecutionPolicy Bypass -File ./run.ps1 typecheck

[unix]
typecheck:
    ./run.sh typecheck

# Fast static quality check (lint + format-check + typecheck)
check: lint format-check typecheck

# Full CI quality gate (lint + format-check + typecheck + unit tests)
[windows]
quality:
    powershell -ExecutionPolicy Bypass -File ./run.ps1 quality

[unix]
quality:
    ./run.sh quality

# On-demand mutation testing on pure-logic & security-boundary modules
# (batch_prompts, trace_logger, secrets_manager, node_utils, llm_common)
# Usage: just mutate                        (all 5 scoped modules, incremental cache)
#        just mutate "batch_prompts.*"      (single module / pattern)
[unix]
[positional-arguments]
mutate *args:
    uvx --from "mutmut>=3.2.0" --with pytest --with numpy --with pillow --with requests --with jinja2 mutmut run "$@"

[windows]
mutate *args:
    uvx --from "mutmut>=3.2.0" --with pytest --with numpy --with pillow --with requests --with jinja2 mutmut run {{args}}

[unix]
[positional-arguments]
mutate-results *args:
    uvx --from "mutmut>=3.2.0" --with pytest mutmut results "$@"

[windows]
mutate-results *args:
    uvx --from "mutmut>=3.2.0" --with pytest mutmut results {{args}}

[unix]
[positional-arguments]
mutate-summary *args:
    ./run.sh py scripts/mutate_summary.py "$@"

[windows]
mutate-summary *args:
    powershell -ExecutionPolicy Bypass -File ./run.ps1 py scripts/mutate_summary.py {{args}}

[unix]
[positional-arguments]
mutate-show *args:
    uvx --from "mutmut>=3.2.0" --with pytest mutmut show "$@"

[windows]
mutate-show *args:
    uvx --from "mutmut>=3.2.0" --with pytest mutmut show {{args}}

[unix]
mutate-clean:
    rm -rf mutants

[windows]
mutate-clean:
    powershell -Command "Remove-Item -Recurse -Force mutants -ErrorAction SilentlyContinue"

# 🧹 Cleanup 🧹
[windows]
clean:
    powershell -Command "Get-ChildItem -Recurse -Filter '__pycache__' | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue; Get-ChildItem -Recurse -Filter '*.pyc' | Remove-Item -Force -ErrorAction SilentlyContinue; Remove-Item -Recurse -Force .pytest_cache, .ruff_cache, mutants -ErrorAction SilentlyContinue"

[unix]
clean:
    find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find . -type f -name "*.pyc" -delete 2>/dev/null || true
    rm -rf .pytest_cache .ruff_cache mutants
