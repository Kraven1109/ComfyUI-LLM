[CmdletBinding()]
param(
    [Parameter(Position=0)]
    [string]$Action = "help",

    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$Arguments
)

$ErrorActionPreference = "Stop"
$ROOT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Definition
[Environment]::SetEnvironmentVariable("ROOT_DIR", $ROOT_DIR, "Process")

function Ensure-Uv {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        return
    }
    Write-Host "[INFO] uv not found. Installing uv..." -ForegroundColor Yellow
    powershell -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    Write-Host "[INFO] uv installed. Please restart your shell or verify PATH if needed." -ForegroundColor Yellow
    exit 0
}

function Import-DotEnvFile {
    param([string]$Path)

    if (-not (Test-Path $Path)) {
        return
    }

    Get-Content $Path | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#")) {
            return
        }

        $parts = $line -split '=', 2
        if ($parts.Count -ne 2) {
            return
        }

        $key = $parts[0].Trim()
        $value = $parts[1].Trim().Trim('"', "'")
        $value = $value -replace '%ROOT_DIR%', $ROOT_DIR -replace '\$\{ROOT_DIR\}', $ROOT_DIR
        if (-not [Environment]::GetEnvironmentVariable($key, 'Process')) {
            [Environment]::SetEnvironmentVariable($key, $value, 'Process')
        }
    }
}

# 1. Load .env file if present
$dotEnvPath = Join-Path $ROOT_DIR ".env"
Import-DotEnvFile $dotEnvPath

# 2. Resolve target virtualenv path (Priority: Shell env / .env -> Default root .venv)
if (-not $env:UV_PROJECT_ENVIRONMENT) {
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $ROOT_DIR ".venv"
}
$env:VIRTUAL_ENV = $env:UV_PROJECT_ENVIRONMENT
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

# 3. Configure PYTHONPATH (project root + scripts)
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$ROOT_DIR;$ROOT_DIR\scripts;$env:PYTHONPATH"
} else {
    $env:PYTHONPATH = "$ROOT_DIR;$ROOT_DIR\scripts"
}

# 4. Ensure path includes user cargo/local bins
$env:PATH = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:PATH"

# 5. Configure hardlink mode
$env:UV_LINK_MODE = "hardlink"

function Show-Usage {
    Write-Output @"
Usage: .\run.ps1 <command> [args...]  (or: just <command> [args...])

Target Environment: $env:UV_PROJECT_ENVIRONMENT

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
  .\run.ps1 py scripts/discover_environment.py
  .\run.ps1 test
  .\run.ps1 test-ui
  .\run.ps1 run ruff check .
  .\run.ps1 sync --all-extras
"@
}

Ensure-Uv

switch ($Action) {
    "run" {
        if (-not $Arguments) {
            Write-Error "[ERROR] Missing command for 'run'"
            exit 2
        }
        uv run --no-sync --link-mode=hardlink @Arguments
        break
    }
    "py" {
        if (-not $Arguments) {
            Write-Error "[ERROR] Missing script/arguments for 'py'"
            exit 2
        }
        uv run --no-sync --link-mode=hardlink python @Arguments
        break
    }
    "test" {
        if ($Arguments) {
            uv run --no-sync --link-mode=hardlink python -m unittest @Arguments
        } else {
            uv run --no-sync --link-mode=hardlink python -m unittest discover -s tests -v
        }
        break
    }
    "test-ui" {
        uv run --no-sync --link-mode=hardlink python scripts/playwright_test_llama_ui.py
        break
    }
    "sync" {
        uv sync --link-mode=hardlink @Arguments
        break
    }
    "sync-all" {
        uv sync --link-mode=hardlink --all-extras --all-groups @Arguments
        break
    }
    "lint" {
        if (Get-Command ruff -ErrorAction SilentlyContinue) {
            ruff check .
        } else {
            uvx ruff check .
        }
        break
    }
    "fix" {
        if (Get-Command ruff -ErrorAction SilentlyContinue) {
            ruff check --fix .
            ruff format .
        } else {
            uvx ruff check --fix .
            uvx ruff format .
        }
        break
    }
    "format" {
        if (Get-Command ruff -ErrorAction SilentlyContinue) {
            ruff format .
        } else {
            uvx ruff format .
        }
        break
    }
    "format-check" {
        if (Get-Command ruff -ErrorAction SilentlyContinue) {
            ruff format . --check
        } else {
            uvx ruff format . --check
        }
        break
    }
    "typecheck" {
        if (Get-Command pyright -ErrorAction SilentlyContinue) {
            pyright .
        } else {
            uvx pyright .
        }
        break
    }
    "quality" {
        Write-Host "==> [1/4] Linting with ruff..." -ForegroundColor Cyan
        if (Get-Command ruff -ErrorAction SilentlyContinue) { ruff check . } else { uvx ruff check . }
        Write-Host "==> [2/4] Checking format with ruff..." -ForegroundColor Cyan
        if (Get-Command ruff -ErrorAction SilentlyContinue) { ruff format . --check } else { uvx ruff format . --check }
        Write-Host "==> [3/4] Typechecking with pyright..." -ForegroundColor Cyan
        if (Get-Command pyright -ErrorAction SilentlyContinue) { pyright . } else { uvx pyright . }
        Write-Host "==> [4/4] Running tests with unittest..." -ForegroundColor Cyan
        uv run --no-sync --link-mode=hardlink python -m unittest discover -s tests -v
        Write-Host "==> All Quality Gates Passed!" -ForegroundColor Green
        break
    }
    "help" {
        Show-Usage
        break
    }
    "-h" {
        Show-Usage
        break
    }
    "--help" {
        Show-Usage
        break
    }
    Default {
        Write-Error "[ERROR] Unknown command: $Action"
        Show-Usage
        exit 2
    }
}
