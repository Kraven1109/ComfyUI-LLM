"""
ComfyUI-LLM - Real-Time Web Knowledge, Deep Research & Grounding Engine
Multi-provider search (Tavily, Exa, Brave, Serper, DuckDuckGo) + Robust Parallel Multi-Article Extraction.
Hardened concurrency, safe stream reading, token context budgeting, and smart key dispatch.
"""

from __future__ import annotations

import functools
import html
import json
import logging
import os
import random
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Force UTF-8 on Windows
_stdout_reconfigure = getattr(sys.stdout, "reconfigure", None)
if callable(_stdout_reconfigure):
    _stdout_reconfigure(encoding="utf-8")

logger = logging.getLogger("comfyui_llm.web")

try:
    from .llm_common import NODE_CATEGORY
except (ImportError, ValueError):
    from llm_common import NODE_CATEGORY

ROOT_DIR = Path(__file__).resolve().parent

_UA_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0",
]

_MEDIA_DOMAINS = frozenset(
    {
        "youtube.com",
        "youtu.be",
        "tiktok.com",
        "instagram.com",
        "vimeo.com",
        "facebook.com",
        "twitter.com",
        "x.com",
        "pinterest.com",
        "twitch.tv",
    }
)

_GATED_DOMAINS = frozenset(
    {
        "wsj.com",
        "nytimes.com",
        "bloomberg.com",
        "economist.com",
        "ft.com",
        "businessinsider.com",
        "thetimes.co.uk",
        "telegraph.co.uk",
    }
)

_BINARY_EXTS = frozenset(
    {
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".rar",
        ".7z",
        ".exe",
        ".iso",
        ".dmg",
        ".mp4",
        ".mkv",
        ".avi",
        ".mov",
        ".mp3",
        ".wav",
        ".flac",
        ".safetensors",
        ".gguf",
        ".bin",
        ".pt",
        ".pth",
        ".onnx",
    }
)

_MAX_STREAM_BYTES = 5 * 1024 * 1024  # 5 MB max body size to prevent memory blowup
_MAX_TOTAL_CONTEXT_CHARS = 32000  # Safe budget (~8,000 tokens) for downstream LLMs


# ---------------------------------------------------------------------------
# Domain & URL Validation
# ---------------------------------------------------------------------------


def _get_random_ua() -> str:
    """Rotates User-Agent strings across requests."""
    return random.choice(_UA_POOL)


def _domain_match(host: str, domain_set: frozenset[str]) -> bool:
    """Exact or suffix domain check (prevents false positives like x.com matching fox.com)."""
    host = host.lower()
    return any(host == d or host.endswith("." + d) for d in domain_set)


def _is_unfetchable_url(url: str) -> bool:
    """Returns True if URL is media, paywalled, or a large binary file."""
    if not url or not url.startswith(("http://", "https://")):
        return True
    try:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        path = (parsed.path or "").lower()

        # Check media & paywalled domains
        if _domain_match(host, _MEDIA_DOMAINS) or _domain_match(host, _GATED_DOMAINS):
            return True

        # Check binary file extensions
        ext = os.path.splitext(path)[1]
        if ext in _BINARY_EXTS:
            return True
    except Exception:
        return True

    return False


def _normalize_url(url: str) -> str:
    """Normalizes URL for deduplication (strips query tracking and trailing slashes)."""
    try:
        parsed = urllib.parse.urlparse(url)
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}".lower()
    except Exception:
        return url.strip().lower()


# ---------------------------------------------------------------------------
# Zero-dependency JSONC Config Parser (Cached)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def load_search_config() -> dict[str, Any]:
    """Reads search API keys and configuration from configs/config.jsonc and env vars (cached)."""
    config: dict[str, Any] = {
        "default_provider": "auto",
        "tavily_api_key": "",
        "brave_api_key": "",
        "serper_api_key": "",
        "exa_api_key": "",
        "jina_api_key": "",
        "timeout": 10.0,
        "max_results": 5,
    }

    cfg_file = ROOT_DIR / "configs" / "config.jsonc"
    if not cfg_file.is_file():
        cfg_file = ROOT_DIR / "configs" / "config.example.jsonc"

    if cfg_file.is_file():
        try:
            text = cfg_file.read_text(encoding="utf-8", errors="replace")
            # Strip single-line comments
            text = re.sub(r"//.*", "", text)
            # Strip multi-line comments
            text = re.sub(r"/\*[\s\S]*?\*/", "", text)
            # Strip trailing commas
            text = re.sub(r",\s*([\]}])", r"\1", text)
            parsed = json.loads(text)
            search_section = parsed.get("search_apis", {})
            if isinstance(search_section, dict):
                config.update(search_section)
        except Exception as e:
            logger.warning(f"Error reading {cfg_file.name}: {e}")

    # Environment variable overrides
    if os.environ.get("TAVILY_API_KEY"):
        config["tavily_api_key"] = os.environ["TAVILY_API_KEY"].strip()
    if os.environ.get("EXA_API_KEY"):
        config["exa_api_key"] = os.environ["EXA_API_KEY"].strip()
    if os.environ.get("BRAVE_API_KEY"):
        config["brave_api_key"] = os.environ["BRAVE_API_KEY"].strip()
    if os.environ.get("SERPER_API_KEY"):
        config["serper_api_key"] = os.environ["SERPER_API_KEY"].strip()
    if os.environ.get("JINA_API_KEY"):
        config["jina_api_key"] = os.environ["JINA_API_KEY"].strip()

    return config


def clear_search_config_cache() -> None:
    """Flushes config cache when reloading settings."""
    load_search_config.cache_clear()


def _resolve_keys(provider: str, api_key_override: str, cfg: dict[str, Any]) -> dict[str, str]:
    """Intelligently routes API keys and overrides without ambiguous regex heuristics."""
    override = api_key_override.strip()
    keys = {
        "tavily": cfg.get("tavily_api_key", ""),
        "exa": cfg.get("exa_api_key", ""),
        "brave": cfg.get("brave_api_key", ""),
        "serper": cfg.get("serper_api_key", ""),
        "jina": cfg.get("jina_api_key", ""),
    }

    if override:
        if provider in keys:
            # Explicit provider gets the override directly
            keys[provider] = override
        elif override.startswith("tvly-"):
            keys["tavily"] = override
        elif override.startswith("BSA"):
            keys["brave"] = override
        elif override.startswith("jina_"):
            keys["jina"] = override
        elif provider == "auto":
            # In auto mode with non-prefixed key: apply to configured default or tavily
            configured_default = cfg.get("default_provider", "auto")
            if configured_default in keys:
                keys[configured_default] = override
            else:
                keys["tavily"] = override

    return keys


# ---------------------------------------------------------------------------
# HTML to Clean Markdown Cascade Extractor
# ---------------------------------------------------------------------------


def clean_html_to_markdown(raw_html: str, max_chars: int = 8000) -> str:
    """Multi-pass HTML cleaner converting web pages into clean, structured Markdown."""
    if not raw_html:
        return ""

    # Pass 1: Try trafilatura if installed in venv
    try:
        import trafilatura  # type: ignore[import-not-found]

        extracted = trafilatura.extract(
            raw_html,
            include_links=False,
            include_images=False,
            include_formatting=True,
            include_tables=True,
            favor_recall=True,
        )
        if extracted and len(extracted.strip()) >= 100:
            return extracted[:max_chars].strip()
    except Exception:
        pass

    # Pass 2: Try readability + markdownify if available
    try:
        from markdownify import markdownify as _md  # type: ignore[import-not-found]
        from readability import Document  # type: ignore[import-not-found]

        doc = Document(raw_html)
        summary = doc.summary()
        if summary and len(summary.strip()) >= 100:
            md_text = _md(summary, heading_style="atx")
            if md_text and len(md_text.strip()) >= 100:
                return md_text[:max_chars].strip()
    except Exception:
        pass

    # Pass 3: Robust Zero-Dependency Structural Regex Extractor
    text = raw_html

    # 1. Strip comments, scripts, styles, metadata, navigational boilerplate
    text = re.sub(r"<!--[\s\S]*?-->", "", text)
    text = re.sub(
        r"<(script|style|nav|header|footer|aside|svg|button|form|noscript|iframe|select)[^>]*>[\s\S]*?<\/\1>",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # 2. Convert headings
    for i in range(6, 0, -1):
        text = re.sub(rf"<h{i}[^>]*>([\s\S]*?)<\/h{i}>", rf"\n\n{'#' * i} \1\n\n", text, flags=re.IGNORECASE)

    # 3. Convert code blocks & inline code
    text = re.sub(r"<pre[^>]*><code[^>]*>([\s\S]*?)<\/code><\/pre>", r"\n\n```\n\1\n```\n\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<pre[^>]*>([\s\S]*?)<\/pre>", r"\n\n```\n\1\n```\n\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<code[^>]*>([\s\S]*?)<\/code>", r"`\1`", text, flags=re.IGNORECASE)

    # 4. Convert lists
    text = re.sub(r"<li[^>]*>([\s\S]*?)<\/li>", r"\n• \1", text, flags=re.IGNORECASE)

    # 5. Convert paragraphs and line breaks
    text = re.sub(r"<p[^>]*>([\s\S]*?)<\/p>", r"\n\n\1\n\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*\/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<hr\s*\/?>", "\n\n---\n\n", text, flags=re.IGNORECASE)

    # 6. Convert tables (GFM format with cell sanitization)
    def _clean_table(match):
        tbl_html = match.group(0)
        rows = re.findall(r"<tr[^>]*>([\s\S]*?)<\/tr>", tbl_html, flags=re.IGNORECASE)
        table_lines = []
        for r_idx, row in enumerate(rows):
            cols = re.findall(r"<(th|td)[^>]*>([\s\S]*?)<\/\1>", row, flags=re.IGNORECASE)
            col_texts = [re.sub(r"<[^>]+>", "", c[1]).strip() for c in cols]
            if col_texts:
                table_lines.append("| " + " | ".join(col_texts) + " |")
                if r_idx == 0:
                    table_lines.append("| " + " | ".join(["---"] * len(col_texts)) + " |")
        return "\n\n" + "\n".join(table_lines) + "\n\n" if table_lines else ""

    text = re.sub(r"<table[^>]*>[\s\S]*?<\/table>", _clean_table, text, flags=re.IGNORECASE)

    # 7. Strip all remaining HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # 8. Unescape HTML entities
    text = html.unescape(text)

    # 9. Clean excessive blank lines & whitespace
    lines = [line.strip() for line in text.splitlines()]
    cleaned_lines = []
    prev_empty = False
    for line in lines:
        if not line:
            if not prev_empty:
                cleaned_lines.append("")
                prev_empty = True
        else:
            cleaned_lines.append(line)
            prev_empty = False

    result = "\n".join(cleaned_lines)
    return result[:max_chars].strip()


# ---------------------------------------------------------------------------
# Search Provider Implementations
# ---------------------------------------------------------------------------


def _search_tavily(
    query: str, api_key: str, max_results: int = 5, search_depth: str = "basic", timeout: float = 10.0
) -> list[dict[str, str]]:
    """Execute search via Tavily API (https://api.tavily.com)."""
    if not api_key:
        return []

    url = "https://api.tavily.com/search"
    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": "advanced" if search_depth == "deep" else "basic",
        "max_results": max_results,
        "include_raw_content": False,
        "include_answer": True,
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": _get_random_ua()},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results: list[dict[str, str]] = []

    if data.get("answer"):
        results.append(
            {
                "title": "⚡ Direct Summary",
                "url": "https://tavily.com",
                "content": str(data["answer"]).strip(),
            }
        )

    raw_items = data.get("results") or []
    for item in raw_items[:max_results]:
        results.append(
            {
                "title": item.get("title") or "Untitled",
                "url": item.get("url") or "",
                "content": item.get("content") or "",
            }
        )
    return results


def _search_exa(query: str, api_key: str, max_results: int = 5, timeout: float = 10.0) -> list[dict[str, str]]:
    """Execute neural search via Exa.ai API (https://api.exa.ai)."""
    if not api_key:
        return []

    url = "https://api.exa.ai/search"
    payload = {"query": query, "num_results": max_results, "contents": {"text": {"max_characters": 1500}}}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "User-Agent": _get_random_ua(),
        },
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results: list[dict[str, str]] = []
    raw_items = data.get("results") or []
    for item in raw_items[:max_results]:
        text_content = ""
        if isinstance(item.get("text"), str):
            text_content = item["text"].strip()
        results.append(
            {
                "title": item.get("title") or "Untitled",
                "url": item.get("url") or "",
                "content": text_content or item.get("snippet") or "",
            }
        )
    return results


def _search_brave(query: str, api_key: str, max_results: int = 5, timeout: float = 10.0) -> list[dict[str, str]]:
    """Execute search via Brave Search API."""
    if not api_key:
        return []

    params = urllib.parse.urlencode({"q": query, "count": max_results})
    url = f"https://api.search.brave.com/res/v1/web/search?{params}"

    req = urllib.request.Request(
        url,
        headers={
            "X-Subscription-Token": api_key,
            "Accept": "application/json",
            "User-Agent": _get_random_ua(),
        },
    )

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results: list[dict[str, str]] = []
    raw_items = data.get("web", {}).get("results") or []
    for item in raw_items[:max_results]:
        results.append(
            {
                "title": item.get("title") or "Untitled",
                "url": item.get("url") or "",
                "content": item.get("description") or "",
            }
        )
    return results


def _search_serper(query: str, api_key: str, max_results: int = 5, timeout: float = 10.0) -> list[dict[str, str]]:
    """Execute search via Serper.dev Google API."""
    if not api_key:
        return []

    url = "https://google.serper.dev/search"
    payload = {"q": query, "num": max_results}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "X-API-KEY": api_key,
            "Content-Type": "application/json",
            "User-Agent": _get_random_ua(),
        },
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results: list[dict[str, str]] = []
    raw_items = data.get("organic") or []
    for item in raw_items[:max_results]:
        results.append(
            {
                "title": item.get("title") or "Untitled",
                "url": item.get("link") or "",
                "content": item.get("snippet") or "",
            }
        )
    return results


def _search_duckduckgo_html(query: str, max_results: int = 5, timeout: float = 10.0) -> list[dict[str, str]]:
    """Zero-key fallback search using DuckDuckGo HTML scraping with proper title extraction."""
    url = "https://html.duckduckgo.com/html/"
    data = urllib.parse.urlencode({"q": query}).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "User-Agent": _get_random_ua(),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Referer": "https://html.duckduckgo.com/",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            html_text = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        logger.warning(f"DuckDuckGo request failed: {e}")
        return []

    results: list[dict[str, str]] = []

    # Extract individual result blocks
    result_blocks = re.findall(r'<div class="result\s[^"]*">([\s\S]*?)<\/div>\s*<\/div>', html_text)
    if not result_blocks:
        result_blocks = re.findall(r'<div class="result__body[^"]*">([\s\S]*?)<\/div>', html_text)

    for block in result_blocks[:max_results]:
        title_match = re.search(r'<a class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>', block)
        snippet_match = re.search(r'<a class="result__snippet"[^>]*>([\s\S]*?)<\/a>', block)

        if title_match:
            raw_url = title_match.group(1)
            raw_title = re.sub(r"<[^>]+>", "", title_match.group(2)).strip()
            raw_snippet = re.sub(r"<[^>]+>", "", snippet_match.group(1)).strip() if snippet_match else ""

            actual_url = raw_url
            if "uddg=" in raw_url:
                u_match = re.search(r"uddg=([^&]+)", raw_url)
                if u_match:
                    actual_url = urllib.parse.unquote(u_match.group(1))
            elif raw_url.startswith("//"):
                actual_url = "https:" + raw_url

            results.append(
                {
                    "title": html.unescape(raw_title) or actual_url.split("//")[-1].split("/")[0],
                    "url": actual_url,
                    "content": html.unescape(raw_snippet),
                }
            )

    # Fallback to snippet blocks if HTML structure shifted
    if not results:
        snippet_blocks = re.findall(r'<a class="result__snippet[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>', html_text)
        for link, snippet_raw in snippet_blocks[:max_results]:
            clean_snippet = re.sub(r"<[^>]+>", "", snippet_raw).strip()
            actual_url = link
            if "uddg=" in link:
                m = re.search(r"uddg=([^&]+)", link)
                if m:
                    actual_url = urllib.parse.unquote(m.group(1))
            elif link.startswith("//"):
                actual_url = "https:" + link

            results.append(
                {
                    "title": actual_url.split("//")[-1].split("/")[0],
                    "url": actual_url,
                    "content": html.unescape(clean_snippet),
                }
            )

    return results


# ---------------------------------------------------------------------------
# Streamed Web Content Reader (with OOM Protection)
# ---------------------------------------------------------------------------


def _safe_stream_read(resp, max_bytes: int = _MAX_STREAM_BYTES) -> bytes:
    """
    Reads HTTP response body in 64KB chunks with strict Content-Length & memory bounds.
    If response exceeds max_bytes, reading terminates immediately to prevent OOM.
    """
    cl = resp.headers.get("Content-Length")
    if cl:
        try:
            if int(cl) > max_bytes:
                return b""
        except (ValueError, TypeError):
            pass

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(64 * 1024)
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total >= max_bytes:
            break
    return b"".join(chunks)


# ---------------------------------------------------------------------------
# URL Web Fetcher (Jina Reader & Direct Fallback)
# ---------------------------------------------------------------------------


def fetch_url_markdown(url: str, max_chars: int = 6000, use_jina: bool = True, jina_api_key: str = "") -> str:
    """Fetches any webpage and converts it to clean, readable Markdown with dead link handling."""
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        return f"*(Invalid URL format: '{url}')*"

    if _is_unfetchable_url(url):
        return f"*(Skipped: URL points to media/binary file or known gated paywall: '{url}')*"

    cfg = load_search_config()
    timeout = float(cfg.get("timeout", 10.0))
    key = jina_api_key or cfg.get("jina_api_key", "")

    # 1. Try Jina Reader first if requested
    if use_jina:
        jina_url = f"https://r.jina.ai/{url}"
        headers = {
            "User-Agent": _get_random_ua(),
            "Accept": "text/markdown, text/plain",
            "X-Timeout": "10",
        }
        if key:
            headers["Authorization"] = f"Bearer {key}"

        req = urllib.request.Request(jina_url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_jina = _safe_stream_read(resp, max_bytes=2 * 1024 * 1024)
                content = raw_jina.decode("utf-8", errors="replace")

                # Validate Jina Reader JSON error payloads (e.g. {"code": 403, "message": ...})
                is_json_error = False
                if content.strip().startswith("{") and ("error" in content or "code" in content):
                    try:
                        err_obj = json.loads(content)
                        if isinstance(err_obj, dict) and ("error" in err_obj or err_obj.get("code", 200) != 200):
                            is_json_error = True
                    except Exception:
                        pass

                if not is_json_error and content and len(content.strip()) >= 100:
                    return content[:max_chars].strip()
        except Exception:
            pass  # Fall through to direct fetch

    # 2. Direct Fetch with detailed error classification (ported from llm_proxy/tools/web.py)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _get_random_ua(),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = _safe_stream_read(resp, max_bytes=_MAX_STREAM_BYTES)
            if not raw_bytes:
                return f"[Skipped: Exceeded maximum stream size limit at `{url}`]"
            raw_html = raw_bytes.decode("utf-8", errors="replace")
            cleaned = clean_html_to_markdown(raw_html, max_chars=max_chars)
            return cleaned if cleaned else f"*(Could not extract readable text from '{url}')*"
    except urllib.error.HTTPError as e:
        if e.code in (404, 410):
            return f"[Dead Link: HTTP {e.code} Not Found at `{url}`]"
        elif e.code in (403, 429, 451):
            return f"[Gated Domain / Access Denied: HTTP {e.code} at `{url}`]"
        return f"[Dead Link: HTTP {e.code} Error at `{url}`]"
    except urllib.error.URLError as e:
        reason = str(e.reason)
        if "timed out" in reason.lower() or "timeout" in reason.lower():
            return f"[Dead Link: Connection Timed Out at `{url}`]"
        elif "getaddrinfo" in reason.lower() or "nodename" in reason.lower():
            return f"[Dead Link: Host/DNS Unreachable at `{url}`]"
        return f"[Dead Link: Unreachable ({reason}) at `{url}`]"
    except TimeoutError:
        return f"[Dead Link: Request Timed Out at `{url}`]"
    except Exception as e:
        return f"[Dead Link: Fetch Failed ({e}) at `{url}`]"


# ---------------------------------------------------------------------------
# Deep Research & Knowledge Synthesizer
# ---------------------------------------------------------------------------


def search_web_knowledge(
    query: str,
    search_mode: str = "deep_research",
    provider: str = "auto",
    max_sources: int = 3,
    max_chars_per_source: int = 6000,
    search_depth: str = "basic",
    api_key_override: str = "",
) -> tuple[str, str]:
    """
    Search multi-tier providers, parallel-fetch full articles (deep research),
    and compile comprehensive ground-truth Markdown context for LLMs with token budgeting.
    """
    query = query.strip()
    if not query:
        return "", ""

    cfg = load_search_config()
    timeout = float(cfg.get("timeout", 10.0))
    keys = _resolve_keys(provider, api_key_override, cfg)

    raw_candidates: list[dict[str, str]] = []
    used_provider = provider

    # 1. Explicit provider selection
    if provider in ("tavily", "exa", "brave", "serper", "duckduckgo"):
        try:
            if provider == "tavily":
                raw_candidates = _search_tavily(query, keys["tavily"], max_sources + 3, search_depth, timeout)
            elif provider == "exa":
                raw_candidates = _search_exa(query, keys["exa"], max_sources + 3, timeout)
            elif provider == "brave":
                raw_candidates = _search_brave(query, keys["brave"], max_sources + 3, timeout)
            elif provider == "serper":
                raw_candidates = _search_serper(query, keys["serper"], max_sources + 3, timeout)
            elif provider == "duckduckgo":
                raw_candidates = _search_duckduckgo_html(query, max_sources + 3, timeout)
        except Exception as e:
            logger.warning(f"Direct search provider '{provider}' failed: {e}")
            return f"*(Search error on provider '{provider}': {e})*", ""
    else:
        # 2. "auto" Mode: Check default_provider from config or run Tier 1 -> Tier 2 -> Tier 3
        configured_default = cfg.get("default_provider", "auto")
        if configured_default == "duckduckgo":
            used_provider = "duckduckgo"
            try:
                raw_candidates = _search_duckduckgo_html(query, max_sources + 3, timeout)
            except Exception as e:
                logger.warning(f"Configured DuckDuckGo default search failed: {e}")
        elif configured_default in keys and keys[configured_default]:
            used_provider = configured_default
            try:
                if configured_default == "tavily":
                    raw_candidates = _search_tavily(query, keys["tavily"], max_sources + 3, search_depth, timeout)
                elif configured_default == "exa":
                    raw_candidates = _search_exa(query, keys["exa"], max_sources + 3, timeout)
                elif configured_default == "brave":
                    raw_candidates = _search_brave(query, keys["brave"], max_sources + 3, timeout)
                elif configured_default == "serper":
                    raw_candidates = _search_serper(query, keys["serper"], max_sources + 3, timeout)
            except Exception as e:
                logger.warning(f"Configured default provider '{configured_default}' failed: {e}, falling back...")

        if not raw_candidates and keys["tavily"]:
            used_provider = "tavily"
            try:
                raw_candidates = _search_tavily(query, keys["tavily"], max_sources + 3, search_depth, timeout)
            except Exception as e:
                logger.warning(f"Tavily failed: {e}, falling back...")

        if not raw_candidates and keys["exa"]:
            used_provider = "exa"
            try:
                raw_candidates = _search_exa(query, keys["exa"], max_sources + 3, timeout)
            except Exception as e:
                logger.warning(f"Exa failed: {e}, falling back...")

        if not raw_candidates and keys["brave"]:
            used_provider = "brave"
            try:
                raw_candidates = _search_brave(query, keys["brave"], max_sources + 3, timeout)
            except Exception as e:
                logger.warning(f"Brave failed: {e}, falling back...")

        if not raw_candidates and keys["serper"]:
            used_provider = "serper"
            try:
                raw_candidates = _search_serper(query, keys["serper"], max_sources + 3, timeout)
            except Exception as e:
                logger.warning(f"Serper failed: {e}, falling back...")

        if not raw_candidates:
            used_provider = "duckduckgo"
            try:
                raw_candidates = _search_duckduckgo_html(query, max_sources + 3, timeout)
            except Exception as e:
                logger.warning(f"DuckDuckGo fallback failed: {e}")

    if not raw_candidates:
        return f"*(No live web search results found for: '{query}')*", ""

    # Filter & Deduplicate candidate URLs
    valid_sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    direct_summary = ""

    for item in raw_candidates:
        u = item.get("url", "")
        if u.startswith("https://tavily.com") and item.get("title") == "⚡ Direct Summary":
            direct_summary = item.get("content", "")
            continue

        norm_u = _normalize_url(u)
        if norm_u in seen_urls:
            continue
        seen_urls.add(norm_u)

        if not _is_unfetchable_url(u):
            valid_sources.append(item)

        if len(valid_sources) >= max_sources:
            break

    # Build sources list from all valid candidates
    sources_list: list[str] = [s["url"] for s in valid_sources if s.get("url", "").strip()]

    # =========================================================================
    # Mode A: Snippets Only (Fast)
    # =========================================================================
    if search_mode == "snippets_only" or not valid_sources:
        md_lines = [
            f"### 🌐 Web Knowledge Search ({used_provider.upper()})",
            f"**Query**: `{query}`\n",
        ]
        if direct_summary:
            md_lines.append(f"**⚡ Direct Summary**: {direct_summary}\n")

        for i, item in enumerate(valid_sources[:max_sources], 1):
            title = item.get("title", "Result")
            url = item.get("url", "")
            content = item.get("content", "").strip()
            md_lines.append(f"#### [{i}] {title}")
            if url:
                md_lines.append(f"**Source**: {url}")
            md_lines.append(f"{content}\n")

        return "\n".join(md_lines), "\n".join(sources_list)

    # =========================================================================
    # Mode B: Deep Research (Parallel Fetch & Read Full Articles)
    # =========================================================================
    def _fetch_article(src: dict[str, str]) -> dict[str, str]:
        url = src["url"]
        title = src.get("title", url)
        # Fetch full article text
        full_text = fetch_url_markdown(url, max_chars=max_chars_per_source, use_jina=True)
        # If extraction failed, dead link, gated paywall, or was empty, fallback to search snippet
        is_failed = (
            not full_text or len(full_text.strip()) < 20 or full_text.startswith(("[Dead Link", "[Gated Domain", "*("))
        )
        if is_failed and src.get("content"):
            full_text = (
                f"*(Note: Live page unreachable/blocked, falling back to indexed search summary)*\n\n{src['content']}"
            )
        return {"title": title, "url": url, "content": full_text}

    # Parallel fetch with bounded total timeout (capped at 12s)
    fetched_articles: list[dict[str, str]] = []
    pool = ThreadPoolExecutor(max_workers=min(len(valid_sources), 4))
    try:
        futures = {pool.submit(_fetch_article, s): s for s in valid_sources}
        try:
            for fut in as_completed(futures, timeout=12.0):
                fetched_articles.append(fut.result())
        except TimeoutError:
            logger.warning("[WebKnowledge] Parallel article fetch reached timeout limit, utilizing completed sources.")
            pool.shutdown(wait=False, cancel_futures=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    # Fallback to serial results if pool returned empty
    if not fetched_articles:
        fetched_articles = [_fetch_article(s) for s in valid_sources[:max_sources]]

    # Compile into structured deep research dossier with total context budgeting
    md_dossier: list[str] = [
        f"# 🌐 Web Deep Research Knowledge ({used_provider.upper()})",
        f"**Research Topic**: `{query}`",
        f"**Sources Analyzed**: {len(fetched_articles)} in-depth articles\n",
    ]

    if direct_summary:
        md_dossier.append(f"> **⚡ Direct Overview**: {direct_summary}\n")

    current_chars = len("\n\n".join(md_dossier))
    truncated_count = 0

    for i, a in enumerate(fetched_articles, 1):
        article_block = f"## [Source {i}] {a['title']}\n**URL**: {a['url']}\n\n{a['content']}\n\n---"
        if current_chars + len(article_block) > _MAX_TOTAL_CONTEXT_CHARS:
            # Context budgeting: truncate remaining if total budget is reached
            remaining = _MAX_TOTAL_CONTEXT_CHARS - current_chars
            if remaining > 500:
                md_dossier.append(article_block[:remaining] + "\n\n[…source content truncated to fit token budget]")
            truncated_count = len(fetched_articles) - i + 1
            break

        md_dossier.append(article_block)
        current_chars += len(article_block)

    if truncated_count > 0:
        md_dossier.append(
            f"> *(Note: {truncated_count} additional sources were omitted to preserve prompt token context budget)*"
        )

    return "\n\n".join(md_dossier), "\n".join(sources_list)


# ===========================================================================
# ComfyUI Node Classes
# ===========================================================================


class ComfyLLMWebKnowledge:
    """Performs deep multi-source research across the live web, reading full articles and injecting ground-truth docs into prompts."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "query": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Topic or documentation to research (e.g. 'MiniMax H3 video generation prompt syntax and camera tags').",
                    },
                ),
                "search_mode": (
                    ["deep_research", "snippets_only"],
                    {
                        "default": "deep_research",
                        "tooltip": "'deep_research' parallel-fetches and reads full articles for in-depth accuracy. 'snippets_only' returns fast search descriptions.",
                    },
                ),
                "provider": (
                    ["auto", "tavily", "exa", "brave", "serper", "duckduckgo"],
                    {
                        "default": "auto",
                        "tooltip": "Search engine provider. 'auto' prioritizes configured API keys (Tavily -> Exa -> Brave -> Serper -> DDG).",
                    },
                ),
                "max_sources": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 10,
                        "step": 1,
                        "tooltip": "Number of top articles to read and synthesize in parallel.",
                    },
                ),
                "max_chars_per_source": (
                    "INT",
                    {
                        "default": 6000,
                        "min": 1000,
                        "max": 25000,
                        "step": 1000,
                        "tooltip": "Maximum character limit per article to manage LLM prompt context window budget.",
                    },
                ),
                "search_depth": (
                    ["basic", "deep"],
                    {
                        "default": "basic",
                        "tooltip": "Tavily search depth setting ('basic' or 'deep').",
                    },
                ),
            },
            "optional": {
                "api_key_override": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional manual API key override.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("context", "sources")
    FUNCTION = "search"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = "Conducts deep web research by searching and reading full articles in parallel, providing ground-truth documentation for local LLMs."

    def search(
        self,
        query: str,
        search_mode: str = "deep_research",
        provider: str = "auto",
        max_sources: int = 3,
        max_chars_per_source: int = 6000,
        search_depth: str = "basic",
        api_key_override: str = "",
    ) -> tuple[str, str]:
        context, sources = search_web_knowledge(
            query=query,
            search_mode=search_mode,
            provider=provider,
            max_sources=max_sources,
            max_chars_per_source=max_chars_per_source,
            search_depth=search_depth,
            api_key_override=api_key_override.strip(),
        )
        return (context, sources)


class ComfyLLMWebFetch:
    """Fetches a specific webpage URL and converts it to pristine Markdown."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": (
                    "STRING",
                    {
                        "default": "https://",
                        "multiline": False,
                        "tooltip": "Target webpage URL (GitHub README, HuggingFace model card, Civitai guide, documentation).",
                    },
                ),
                "max_chars": (
                    "INT",
                    {
                        "default": 8000,
                        "min": 500,
                        "max": 50000,
                        "step": 500,
                        "tooltip": "Maximum character limit for the extracted Markdown text.",
                    },
                ),
                "use_jina_reader": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Use Jina Reader (https://r.jina.ai) to transform webpage into pristine Markdown.",
                    },
                ),
            },
            "optional": {
                "jina_api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional Jina Reader API key override.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("markdown_text", "url")
    FUNCTION = "fetch"
    CATEGORY = NODE_CATEGORY
    DESCRIPTION = (
        "Downloads webpage content and extracts clean, LLM-ready Markdown with table and code block formatting."
    )

    def fetch(
        self, url: str, max_chars: int = 8000, use_jina_reader: bool = True, jina_api_key: str = ""
    ) -> tuple[str, str]:
        text = fetch_url_markdown(url=url, max_chars=max_chars, use_jina=use_jina_reader, jina_api_key=jina_api_key)
        return (text, url)


NODE_CLASS_MAPPINGS = {
    "ComfyLLMWebKnowledge": ComfyLLMWebKnowledge,
    "ComfyLLMWebFetch": ComfyLLMWebFetch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ComfyLLMWebKnowledge": "🌐 LLM Web Deep Research (Auto Search & Read)",
    "ComfyLLMWebFetch": "🔗 LLM Direct URL Reader (Single Page)",
}
