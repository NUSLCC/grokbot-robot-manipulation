#!/usr/bin/env python3
"""Aggregate AnyH eval JSONs into per-horizon success rates with Wilson 95% CIs.

Usage:
  python scripts/lib/anyh_report.py --task square --seed 42 --epochs 300 --commit SHA \\
      --eval-json /path/h2.json /path/h8.json ...

Each --eval-json is the file written by upstream scripts/eval_robomimic.py --out.
Prints one line per horizon plus a compact AnyH METRIC line for results.sh.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Iterable, List, Tuple


# Paper Table 2 (arXiv 2612.04360 §4.2): Square, N=300, three-seed mean±std for Ours / Spec.
PAPER_TABLE2_OURS = {2: (0.403, 0.038), 4: (0.619, 0.032), 8: (0.892, 0.024), 16: (0.837, 0.022), 32: (0.820, 0.029)}
PAPER_TABLE2_SPEC = {2: (0.017, 0.012), 4: (0.278, 0.034), 8: (0.846, 0.035), 16: (0.820, 0.032), 32: (0.423, 0.042)}


def wilson_ci(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion (Wilson 1927)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    lo = max(0.0, (centre - half) / denom)
    hi = min(1.0, (centre + half) / denom)
    return lo, hi


def load_eval(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summarize(paths: Iterable[str], *, skip_missing: bool = False) -> List[dict]:
    rows = []
    for path in paths:
        if not os.path.isfile(path):
            msg = f"anyh_report: missing eval json {path}"
            if skip_missing:
                print(msg + " (skipped)", flush=True)
                continue
            raise FileNotFoundError(msg)
        try:
            d = load_eval(path)
        except (OSError, json.JSONDecodeError) as exc:
            msg = f"anyh_report: unreadable eval json {path}: {exc}"
            if skip_missing:
                print(msg + " (skipped)", flush=True)
                continue
            raise
        eps = d.get("episodes") or []
        n = len(eps) if eps else int(d.get("n_episodes") or 0)
        if eps:
            k = sum(1 for e in eps if e.get("success"))
            sr = k / n if n else float(d.get("success_rate", 0.0))
        else:
            sr = float(d.get("success_rate", 0.0))
            k = int(round(sr * n)) if n else 0
        lo, hi = wilson_ci(k, n) if n else (float("nan"), float("nan"))
        partial = bool(d.get("partial")) or (
            "n_episodes" in d and n < int(d.get("n_episodes") or n)
        )
        rows.append({
            "path": path,
            "h": int(d.get("h", -1)),
            "controller": d.get("controller", "fixed"),
            "success_rate": sr,
            "successes": k,
            "n": n,
            "ci_lo": lo,
            "ci_hi": hi,
            "ckpt": d.get("ckpt", ""),
            "partial": partial,
        })
    rows.sort(key=lambda r: (r["h"] if r["h"] >= 0 else 999, r["controller"]))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="square")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--commit", default="")
    ap.add_argument("--eval-json", nargs="+", required=True)
    ap.add_argument(
        "--skip-missing",
        action="store_true",
        help="skip missing/unreadable JSON paths instead of failing (partial multi-horizon runs)",
    )
    ap.add_argument("--paper-table2", action="store_true",
                    help="also print paper Table 2 Ours/Spec numbers for comparison")
    args = ap.parse_args()

    rows = summarize(args.eval_json, skip_missing=args.skip_missing)
    if not rows:
        print("AnyH METRIC n/a (no eval json)", flush=True)
        return 1

    for r in rows:
        label = f"h={r['h']}" if r["controller"] == "fixed" else f"ctrl={r['controller']}"
        partial = " partial" if r.get("partial") else ""
        print(
            f"AnyH {label} success={r['success_rate']:.3f} "
            f"n={r['n']} successes={r['successes']} "
            f"ci95=[{r['ci_lo']:.3f},{r['ci_hi']:.3f}]{partial}",
            flush=True,
        )

    parts = []
    for r in rows:
        if r["controller"] != "fixed" or r["h"] < 0:
            continue
        pct = 100.0 * r["success_rate"]
        suffix = "*" if r.get("partial") else ""
        parts.append(
            f"h{r['h']}={pct:.1f}%[{100*r['ci_lo']:.1f}-{100*r['ci_hi']:.1f}]{suffix}"
        )
    # Prefer a common n when all rows match; otherwise note per-horizon n via the detail lines.
    ns = {r["n"] for r in rows}
    n_eps = next(iter(ns)) if len(ns) == 1 else "mixed"
    meta = f"{args.task} seed={args.seed}"
    if args.epochs:
        meta += f" epochs={args.epochs}"
    if args.commit:
        meta += f" commit={args.commit[:12]}"
    metric = f"AnyH METRIC {meta}: " + " ".join(parts) + f" (n={n_eps} eps)"
    print(metric, flush=True)

    if args.paper_table2:
        print(
            "AnyH PAPER Table2 Square (arXiv 2612.04360, N=300, 3-seed mean±std): "
            "Ours h2=.403±.038 h4=.619±.032 h8=.892±.024 h16=.837±.022 h32=.820±.029; "
            "Spec h2=.017±.012 h4=.278±.034 h8=.846±.035 h16=.820±.032 h32=.423±.042",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
