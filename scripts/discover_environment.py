import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from typing import Any

HOST_TOOL_SPECS: dict[str, dict[str, list[Any]]] = {
    "Search & Text": {
        "rg": ["--version", r"ripgrep\s+([\d\.]+)"],
        "fd": ["--version", r"fd\s+([\d\.]+)"],
        "grep": ["--version", r"grep.*?([\d\.]+)"],
        "jq": ["--version", r"jq-([\d\.]+)"],
        "sed": ["--version", r"sed.*?([\d\.]+)"],
        "awk": ["-W", r"version\s+([\d\.]+)"],
    },
    "File & View": {
        "bat": ["--version", r"bat\s+([\d\.]+)"],
        "cat": ["--version", r"cat.*?([\d\.]+)"],
        "tar": ["--version", r"bsdtar\s+([\d\.]+)"],
        "7z": ["-h", r"7-Zip.*?([\d\.]+)"],
    },
    "VCS & Workflow": {
        "git": ["--version", r"git\s+version\s+([\d\.]+?)(?:\.windows|\s|$)"],
        "gh": ["--version", r"gh\s+version\s+([\d\.]+)"],
        "just": ["--version", r"just\s+([\d\.]+)"],
        "docker": ["--version", r"Docker\s+version\s+([\d\.]+)"],
    },
    "Python & Virtualenv": {
        "uv": ["--version", r"uv\s+([\d\.]+)"],
        "python": ["--version", r"Python\s+([\d\.]+)"],
    },
    "JS / TS Engines": {
        "node": ["--version", r"v?([\d\.]+)"],
        "bun": ["--version", r"([\d\.]+)"],
        "npm": ["--version", r"([\d\.]+)"],
        "pnpm": ["--version", r"([\d\.]+)"],
        "deno": ["--version", r"deno\s+([\d\.]+)"],
    },
    "Shells": {
        "pwsh": ["-v", r"PowerShell\s+([\d\.]+)"],
        "powershell": ["-Command", r"(\d+\.\d+)", "$PSVersionTable.PSVersion.ToString()"],
        "bash": ["--version", r"GNU\s+bash,\s+version\s+([\d\.]+)"],
        "wsl": ["--help", r"wsl\s+\[argument\]"],
    },
    "Network": {
        "curl": ["--version", r"curl\s+([\d\.]+)"],
        "wget": ["--version", r"Wget\s+([\d\.]+)"],
    },
}

VENV_DEV_PACKAGES: list[str] = [
    "ruff",
    "pyright",
    "pytest",
    "pytest-asyncio",
    "torch",
    "transformers",
    "accelerate",
    "bitsandbytes",
    "playwright",
]


def _get_clean_cli_version(exe_path: str, spec: list[Any]) -> str:
    flag = spec[0]
    pattern = spec[1] if len(spec) > 1 else None
    extra_arg = spec[2] if len(spec) > 2 else None

    cmd = [exe_path, flag]
    if extra_arg:
        cmd.append(extra_arg)

    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1.0,
            encoding="utf-8",
            errors="ignore",
        )
        output = (res.stdout or res.stderr or "").strip().replace("\x00", "")
        if pattern:
            match = re.search(pattern, output, re.IGNORECASE)
            if match:
                return match.group(1) if match.groups() else match.group(0)
        first_line = output.splitlines()[0].strip() if output else ""
        return first_line[:30] if first_line else "Available"
    except Exception:
        return "Available"


def probe_venv_packages() -> dict[str, str]:
    """Inspects installed packages directly in the active Python environment."""
    installed: dict[str, str] = {}
    for pkg in VENV_DEV_PACKAGES:
        try:
            ver = importlib.metadata.version(pkg)
            installed[pkg] = ver
        except importlib.metadata.PackageNotFoundError:
            pass
    return installed


def probe_environment() -> tuple[dict[str, str], dict[str, dict[str, str]], list[str], dict[str, str]]:
    env_info = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": f"{sys.version.split()[0]} ({sys.executable})",
        "venv": os.environ.get("UV_PROJECT_ENVIRONMENT", "Not Set"),
        "utf8": "Active (1)" if os.environ.get("PYTHONUTF8") == "1" else "Not Set",
        "pythonpath": os.environ.get("PYTHONPATH", "Not Set"),
    }

    available_by_cat: dict[str, dict[str, str]] = {}
    missing_tools: list[str] = []

    for cat, tools in HOST_TOOL_SPECS.items():
        avail_map: dict[str, str] = {}
        for tool, spec in tools.items():
            exe_path = shutil.which(tool)
            if exe_path:
                ver = _get_clean_cli_version(exe_path, spec)
                avail_map[tool] = ver
            else:
                missing_tools.append(tool)
        if avail_map:
            available_by_cat[cat] = avail_map

    venv_pkgs = probe_venv_packages()
    return env_info, available_by_cat, missing_tools, venv_pkgs


def _determine_agent_toolchain(available: dict[str, dict[str, str]], venv_pkgs: dict[str, str]) -> dict[str, str]:
    search_tools = available.get("Search & Text", {})
    file_tools = available.get("File & View", {})
    vcs_tools = available.get("VCS & Workflow", {})
    py_tools = available.get("Python & Virtualenv", {})
    js_tools = available.get("JS / TS Engines", {})
    shell_tools = available.get("Shells", {})

    quality_status: list[str] = []
    if "ruff" in venv_pkgs:
        quality_status.append("ruff")
    if "pyright" in venv_pkgs:
        quality_status.append("pyright")
    if "pytest" in venv_pkgs:
        quality_status.append("pytest")
    elif "uv" in py_tools:
        quality_status.append("uvx (ruff, pyright) + unittest")

    return {
        "Search": "rg (ripgrep)" if "rg" in search_tools else ("grep" if "grep" in search_tools else "Native/Python"),
        "View": "bat" if "bat" in file_tools else ("cat" if "cat" in file_tools else "Native/Python"),
        "Runner": "just + uv"
        if ("just" in vcs_tools and "uv" in py_tools)
        else ("uv" if "uv" in py_tools else "python"),
        "Shell": "pwsh" if "pwsh" in shell_tools else ("bash" if "bash" in shell_tools else "powershell"),
        "JS/TS": "bun" if "bun" in js_tools else ("node" if "node" in js_tools else "None"),
        "Quality": " + ".join(quality_status) if quality_status else "Not installed",
    }


def format_text_report() -> str:
    env_info, available_by_cat, missing_tools, venv_pkgs = probe_environment()
    toolchain = _determine_agent_toolchain(available_by_cat, venv_pkgs)

    lines = [
        "=== HOST ENVIRONMENT & TOOLCHAIN DISCOVERY ===",
        f"OS          : {env_info['os']}",
        f"Python      : {env_info['python']}",
        f"Venv        : {env_info['venv']}",
        f"UTF-8 / Path: UTF8={env_info['utf8']} | PYTHONPATH={env_info['pythonpath']}",
        "--- AGENT DIRECTIVES (Primary Toolchain) ---",
        f"    Search : {toolchain['Search']}",
        f"    Runner : {toolchain['Runner']} (Shell: {toolchain['Shell']})",
        f"    Quality: just quality ({toolchain['Quality']})",
        f"    JS/Web : {toolchain['JS/TS']}",
        "--- INSTALLED CLI TOOLS BY CATEGORY ---",
    ]

    for cat, tools in available_by_cat.items():
        formatted_tools = [f"{t} ({v})" for t, v in tools.items()]
        lines.append(f"    {cat:20}: " + ", ".join(formatted_tools))

    if venv_pkgs:
        pkgs_str = ", ".join([f"{k} ({v})" for k, v in venv_pkgs.items()])
        lines.append("--- VENV DEV & QUALITY PACKAGES ---")
        lines.append(f"    {pkgs_str}")

    lines.append(f"--- MISSING CLI TOOLS ({len(missing_tools)}) ---")
    lines.append("  " + ", ".join(missing_tools))
    lines.append("===============================================")
    return "\n".join(lines)


def format_json_report() -> str:
    env_info, available_by_cat, missing_tools, venv_pkgs = probe_environment()
    toolchain = _determine_agent_toolchain(available_by_cat, venv_pkgs)
    data = {
        "environment": env_info,
        "primary_toolchain": toolchain,
        "cli_tools": available_by_cat,
        "venv_packages": venv_pkgs,
        "missing_cli_tools": missing_tools,
    }
    return json.dumps(data, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Host Environment & Capability Discovery")
    parser.add_argument("--json", action="store_true", help="Output compact JSON format")
    args = parser.parse_args()

    if args.json:
        print(format_json_report())
    else:
        print(format_text_report())


if __name__ == "__main__":
    main()
