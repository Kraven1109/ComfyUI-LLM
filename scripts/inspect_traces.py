#!/usr/bin/env python3
"""Inspect, mine failures, tag feedback, and export replay datasets from ComfyUI-LLM traces.

Examples:
    python scripts/inspect_traces.py --stats
    python scripts/inspect_traces.py --last 10
    python scripts/inspect_traces.py --flagged
    python scripts/inspect_traces.py --run-id a1b2c3d4e5
    python scripts/inspect_traces.py --tag a1b2c3d4e5 bad --note "re-described jacket pattern"
    python scripts/inspect_traces.py --flagged --export-replay _scratch/replay_cases.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from trace_logger import load_debug_log_config


def _resolve_dir(cli_dir: str | None) -> Path:
    if cli_dir:
        p = Path(cli_dir).expanduser()
        return p if p.is_absolute() else (_REPO_ROOT / p).resolve()
    cfg = load_debug_log_config()
    p = Path(cfg.dir).expanduser()
    return p if p.is_absolute() else (_REPO_ROOT / p).resolve()


def _load_feedback_map(log_dir: Path) -> dict[str, dict[str, Any]]:
    fb_file = log_dir / "feedback.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if not fb_file.exists():
        return out
    for line in fb_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            rid = str(obj.get("run_id") or "")
            if rid:
                out[rid] = obj
        except json.JSONDecodeError:
            continue
    return out


def _load_records(log_dir: Path, *, days: int = 0) -> list[dict[str, Any]]:
    if not log_dir.exists():
        return []
    cutoff = (_dt.date.today() - _dt.timedelta(days=days)) if days > 0 else None
    fb_map = _load_feedback_map(log_dir)
    records: list[dict[str, Any]] = []
    for fp in sorted(log_dir.glob("*.jsonl")):
        if fp.name == "feedback.jsonl":
            continue
        if cutoff is not None:
            try:
                file_day = _dt.date.fromisoformat(fp.name[:10])
                if file_day < cutoff:
                    continue
            except ValueError:
                pass
        for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = str(rec.get("run_id") or "")
            if rid in fb_map:
                rec["feedback"] = fb_map[rid]
            rec["_source_file"] = fp.name
            records.append(rec)
    return records


def _filter_records(
    records: list[dict[str, Any]],
    *,
    profile: str = "",
    preset: str = "",
    status: str = "",
    flagged: bool = False,
    feedback_label: str = "",
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    p_low = profile.lower().strip()
    pr_low = preset.lower().strip()
    st_low = status.lower().strip()
    fb_low = feedback_label.lower().strip()
    for r in records:
        eng = r.get("engine") or {}
        cfg = r.get("config") or {}
        if p_low and p_low not in str(eng.get("profile_id") or eng.get("model_id") or "").lower():
            continue
        if pr_low and pr_low not in str(cfg.get("prompt_preset") or "").lower():
            continue
        if st_low and str(r.get("status") or "").lower() != st_low:
            continue
        if flagged and str(r.get("status") or "ok") == "ok" and not (r.get("signals") or []):
            fb = r.get("feedback") or {}
            if str(fb.get("label") or "").lower() != "bad":
                continue
        if fb_low:
            fb = r.get("feedback") or {}
            if str(fb.get("label") or "").lower() != fb_low:
                continue
        out.append(r)
    return out


def _print_stats(records: list[dict[str, Any]]) -> None:
    if not records:
        print("No trace records found.")
        return
    status_counts = Counter(str(r.get("status") or "unknown") for r in records)
    signal_counts = Counter(sig for r in records for sig in (r.get("signals") or []))
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        eng = r.get("engine") or {}
        cfg = r.get("config") or {}
        key = (
            str(eng.get("profile_id") or eng.get("model_id") or r.get("node_type") or "unknown"),
            str(cfg.get("prompt_preset") or "Manual"),
        )
        by_group[key].append(r)

    print(f"Total traces: {len(records)} | Status: {dict(status_counts)}")
    if signal_counts:
        print(f"Signals:      {dict(signal_counts)}")
    print("-" * 104)
    print(
        f"{'Profile / Model':34s} | {'Preset':28s} | {'N':>3s} | {'AvgLat':>6s} | {'Words':>5s} | {'KVHit':>5s} | {'Flags':>5s}"
    )
    print("-" * 104)
    for (prof, preset), items in sorted(by_group.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        n = len(items)
        avg_lat = sum(float((i.get("outputs") or {}).get("latency_s") or 0.0) for i in items) / n
        avg_w = sum(int((i.get("outputs") or {}).get("tweaked_words") or 0) for i in items) / n
        kv_vals = [
            float((i.get("outputs") or {})["kv_cache_hit_ratio"])
            for i in items
            if (i.get("outputs") or {}).get("kv_cache_hit_ratio") is not None
        ]
        kv_str = f"{(sum(kv_vals) / len(kv_vals)) * 100:4.0f}%" if kv_vals else "  n/a"
        flag_n = sum(1 for i in items if i.get("status") != "ok" or i.get("signals"))
        print(
            f"{prof[:34]:34s} | {preset[:28]:28s} | {n:3d} | {avg_lat:5.1f}s | {avg_w:5.0f} | {kv_str:>5s} | {flag_n:5d}"
        )


def _print_compact_list(records: list[dict[str, Any]], limit: int) -> None:
    if not records:
        print("No matching trace records.")
        return
    subset = records[-limit:] if limit > 0 else records
    for r in subset:
        eng = r.get("engine") or {}
        cfg = r.get("config") or {}
        inp = r.get("inputs") or {}
        out = r.get("outputs") or {}
        model = str(eng.get("profile_id") or eng.get("model_id") or r.get("node_type"))
        preset = str(cfg.get("prompt_preset") or "Manual")
        raw_p = " ".join(str(inp.get("raw_prompt") or "").split())[:68]
        sigs = ",".join(r.get("signals") or [])
        fb = r.get("feedback") or {}
        fb_tag = f" [fb:{fb.get('label')}]" if fb.get("label") else ""
        kv = out.get("kv_cache_hit_ratio")
        kv_s = f" kv={int(kv * 100)}%" if kv is not None else ""
        print(
            f"{r.get('ts', '')[:19]} #{r.get('run_id', '')} [{r.get('status', '?')}] "
            f"{model} | {preset} | {inp.get('image_count', 0)}img | "
            f"{out.get('latency_s', 0)}s {out.get('tweaked_words', 0)}w{kv_s}"
            f"{(' | signals=' + sigs) if sigs else ''}{fb_tag}\n"
            f"    raw: {raw_p}"
        )


def _print_detail(record: dict[str, Any], log_dir: Path) -> None:
    comp = record.get("compiled") or {}
    sp_file = comp.get("system_prompt_file")
    detail = dict(record)
    detail.pop("_source_file", None)
    if sp_file:
        full_sp = log_dir / sp_file
        if full_sp.exists():
            detail["compiled"] = {**comp, "system_prompt_preview": full_sp.read_text(encoding="utf-8")[:500]}
    print(json.dumps(detail, indent=2, ensure_ascii=False))


def _append_feedback(log_dir: Path, run_id: str, label: str, note: str) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    fb_file = log_dir / "feedback.jsonl"
    entry = {
        "ts": _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds"),
        "run_id": run_id,
        "label": label.strip().lower(),
        "note": note.strip(),
    }
    with fb_file.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"Saved feedback for #{run_id} -> {entry['label']}" + (f" ({entry['note']})" if entry["note"] else ""))


def _export_replay(records: list[dict[str, Any]], out_path: Path, log_dir: Path) -> None:
    cases: list[dict[str, Any]] = []
    for r in records:
        inp = r.get("inputs") or {}
        cfg = r.get("config") or {}
        eng = r.get("engine") or {}
        out = r.get("outputs") or {}
        images = []
        for img in inp.get("images") or []:
            thumb_rel = img.get("thumb")
            images.append(
                {
                    "slot": img.get("slot"),
                    "sha256_12": img.get("sha256_12"),
                    "thumb_path": str((log_dir / thumb_rel).resolve()) if thumb_rel else None,
                }
            )
        cases.append(
            {
                "run_id": r.get("run_id"),
                "ts": r.get("ts"),
                "source_profile": eng.get("profile_id") or eng.get("model_id"),
                "prompt_preset": cfg.get("prompt_preset"),
                "output_format": cfg.get("output_format"),
                "ref_image_mode": cfg.get("ref_image_mode"),
                "raw_prompt": inp.get("raw_prompt"),
                "raw_system_prompt": inp.get("raw_system_prompt"),
                "images": images,
                "baseline_output": out.get("tweaked_prompt"),
                "baseline_status": r.get("status"),
                "baseline_signals": r.get("signals") or [],
                "feedback": r.get("feedback"),
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {len(cases)} replay case(s) to {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and mine ComfyUI-LLM JSONL prompt traces.")
    parser.add_argument("--dir", default=None, help="Override trace directory (defaults to configs/config.jsonc).")
    parser.add_argument("--days", type=int, default=0, help="Only inspect traces from the last N days.")
    parser.add_argument("--profile", default="", help="Substring filter on profile_id / model_id.")
    parser.add_argument("--preset", default="", help="Substring filter on prompt_preset.")
    parser.add_argument("--status", default="", help="Filter by status (ok|error|reasoning_exhausted).")
    parser.add_argument("--flagged", action="store_true", help="Only show errors, signal warnings, or bad feedback.")
    parser.add_argument("--feedback", default="", help="Filter by feedback label (e.g. good|bad).")
    parser.add_argument("--stats", action="store_true", help="Show aggregated latency, word, KV-cache & flag stats.")
    parser.add_argument("--last", type=int, default=15, help="Show last N matching traces (default: 15).")
    parser.add_argument("--run-id", default="", help="Show full JSON detail for a single run_id.")
    parser.add_argument(
        "--tag", nargs=2, metavar=("RUN_ID", "LABEL"), help="Tag a run_id with feedback (good|bad|...)."
    )
    parser.add_argument("--note", default="", help="Optional note when using --tag.")
    parser.add_argument("--export-replay", default="", help="Export matching traces as a replay JSON dataset.")
    args = parser.parse_args()

    log_dir = _resolve_dir(args.dir)
    if args.tag:
        _append_feedback(log_dir, args.tag[0], args.tag[1], args.note)
        return 0

    records = _load_records(log_dir, days=args.days)
    if args.run_id:
        match = next((r for r in records if str(r.get("run_id")) == args.run_id.strip()), None)
        if not match:
            print(f"Run ID '{args.run_id}' not found in {log_dir}.")
            return 1
        _print_detail(match, log_dir)
        return 0

    filtered = _filter_records(
        records,
        profile=args.profile,
        preset=args.preset,
        status=args.status,
        flagged=args.flagged,
        feedback_label=args.feedback,
    )

    if args.export_replay:
        _export_replay(filtered, Path(args.export_replay), log_dir)
        return 0

    if args.stats:
        _print_stats(filtered)
        return 0

    _print_compact_list(filtered, args.last)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
