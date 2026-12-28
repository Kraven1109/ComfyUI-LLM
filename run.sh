#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROOT_DIR
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

ensure_uv() {
    if command -v uv >/dev/null 2>&1; then
        return
    fi
    echo "[INFO] uv not found. Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    echo "[INFO] uv installed. Please ensure ~/.local/bin or ~/.cargo/bin is in your PATH."
    exit 0
}

load_env() {
    local file="$1"
    if [[ -f "$file" ]]; then
        while IFS= read -r line || [[ -n "$line" ]]; do
            line="$(echo "$line" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
            [[ -z "$line" || "$line" =~ ^# ]] && continue
            if [[ "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
                key="${BASH_REMATCH[1]}"
                val="${BASH_REMATCH[2]}"
                # Strip wrapping quotes
                val="${val#\"}"
                val="${val%\"}"
                val="${val#\'}"
                val="${val%\'}"
                val="${val//\$\{ROOT_DIR\}/$ROOT_DIR}"
                val="${val//\%ROOT_DIR\%/$ROOT_DIR}"
                val="${val/#\~/$HOME}"
                if [[ -z "${!key:-}" ]]; then
                    export "$key=$val"
                fi
            fi
        done < "$file"
    fi
}

# 1. Load .env if present
load_env "${ROOT_DIR}/.env"

# 2. Resolve target virtualenv path (Priority: Shell env / .env -> Default root .venv)
if [[ -z "${UV_PROJECT_ENVIRONMENT:-}" ]]; then
    export UV_PROJECT_ENVIRONMENT="${ROOT_DIR}/.venv"
fi
export VIRTUAL_ENV="${UV_PROJECT_ENVIRONMENT}"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

if [[ -n "${PYTHONPATH:-}" ]]; then
    export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/scripts:${PYTHONPATH}"
else
    export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/scripts"
fi

export UV_LINK_MODE=hardlink

ensure_uv

show_usage() {
    cat <<EOF
Usage: ./run.sh <command> [args...]  (or: just <command> [args...])

Target Environment: ${UV_PROJECT_ENVIRONMENT}

Commands:
  py <script> [args...]    Run Python script in project venv (uv run python ...)
  run <cmd> [args...]      Run ad-hoc CLI tool/command in project venv (uv run ...)
  test [args...]           Run pytest test suite (uv run pytest ...)
  test-ui                  Run Playwright UI test suite for ComfyUI canvas
  sync [args...]           Sync dependencies into project venv (uv sync ...)
  sync-all                 Sync dependencies with all optional extras / groups
  lint                     Check code with ruff
  fix                      Fix code formatting & lint issues with ruff
  format                   Format code with ruff
  format-check             Check formatting without modifying files
  typecheck                Run type checking with pyright
  quality                  Run full quality gate (lint, format-check, typecheck, test)
  help                     Show this help message

Examples:
  ./run.sh py scripts/discover_environment.py
  ./run.sh test
  ./run.sh test-ui
  ./run.sh run ruff check .
  ./run.sh sync --all-extras
EOF
}

cmd="${1:-help}"
if [[ $# -gt 0 ]]; then
    shift
fi

case "${cmd}" in
    run)
        if [[ $# -eq 0 ]]; then
            echo "[ERROR] Missing command for 'run'" >&2
            exit 2
        fi
        exec uv run --no-sync --link-mode=hardlink "$@"
        ;;
    py)
        if [[ $# -eq 0 ]]; then
            echo "[ERROR] Missing script/arguments for 'py'" >&2
            exit 2
        fi
        exec uv run --no-sync --link-mode=hardlink python "$@"
        ;;
    test)
        if [[ $# -gt 0 ]]; then
            exec uv run --no-sync --link-mode=hardlink python -m unittest "$@"
        else
            exec uv run --no-sync --link-mode=hardlink python -m unittest discover -s tests -v
        fi
        ;;
    test-ui)
        exec uv run --no-sync --link-mode=hardlink python scripts/playwright_test_llm_ui.py
        ;;
    sync)
        exec uv sync --link-mode=hardlink "$@"
        ;;
    sync-all)
        exec uv sync --link-mode=hardlink --all-extras --all-groups "$@"
        ;;
    lint)
        if command -v ruff >/dev/null 2>&1; then ruff check .; else uvx ruff check .; fi
        ;;
    fix)
        if command -v ruff >/dev/null 2>&1; then ruff check --fix .; ruff format .; else uvx ruff check --fix .; uvx ruff format .; fi
        ;;
    format)
        if command -v ruff >/dev/null 2>&1; then ruff format .; else uvx ruff format .; fi
        ;;
    format-check)
        if command -v ruff >/dev/null 2>&1; then ruff format . --check; else uvx ruff format . --check; fi
        ;;
    typecheck)
        pyright_args=(".")
        if [[ -x "${UV_PROJECT_ENVIRONMENT}/bin/python" ]]; then
            pyright_args=("--pythonpath" "${UV_PROJECT_ENVIRONMENT}/bin/python" ".")
        fi
        if command -v pyright >/dev/null 2>&1; then pyright "${pyright_args[@]}"; else uvx pyright "${pyright_args[@]}"; fi
        ;;
    quality)
        echo "==> [1/4] Linting with ruff..."
        if command -v ruff >/dev/null 2>&1; then ruff check .; else uvx ruff check .; fi
        echo "==> [2/4] Checking format with ruff..."
        if command -v ruff >/dev/null 2>&1; then ruff format . --check; else uvx ruff format . --check; fi
        echo "==> [3/4] Typechecking with pyright..."
        pyright_args=(".")
        if [[ -x "${UV_PROJECT_ENVIRONMENT}/bin/python" ]]; then
            pyright_args=("--pythonpath" "${UV_PROJECT_ENVIRONMENT}/bin/python" ".")
        fi
        if command -v pyright >/dev/null 2>&1; then pyright "${pyright_args[@]}"; else uvx pyright "${pyright_args[@]}"; fi
        echo "==> [4/4] Running tests with unittest..."
        uv run --no-sync --link-mode=hardlink python -m unittest discover -s tests -v
        echo "==> All Quality Gates Passed!"
        ;;
    help|-h|--help)
        show_usage
        ;;
    *)
        echo "[ERROR] Unknown command: ${cmd}" >&2
        show_usage
        exit 2
        ;;
esac
