#!/usr/bin/env python3
"""Eval wrapper: put upstream AnyH on ``sys.path``, disable robosuite numba, run eval_robomimic.py.

Square (NutAssembly) + offscreen rendering is unsafe with numba enabled (robosuite macros TODO).
Must set ENABLE_NUMBA=False before robosuite's jit decorators bind.

``anyh`` is not pip-installed; resolve the checkout via ANYH_ROOT / ``--anyh-root`` /
the parent of the upstream eval script (see ``anyh_paths.py``).
"""

from __future__ import annotations

import os
import runpy
import sys

_LIB = os.path.dirname(os.path.abspath(__file__))
if _LIB not in sys.path:
    sys.path.insert(0, _LIB)

from anyh_paths import ensure_anyh_root  # noqa: E402


def _import_check(anyh_root: str | None) -> int:
    root = ensure_anyh_root(anyh_root)
    import anyh.robomimic_compat  # noqa: F401

    print(f"anyh_eval: import-check ok ANYH_ROOT={root}", flush=True)
    return 0


def main() -> None:
    # CI / dry-run: resolve path + import anyh without needing robosuite / a real eval script.
    if len(sys.argv) >= 2 and sys.argv[1] == "--import-check":
        anyh_root = None
        rest = sys.argv[2:]
        if rest and rest[0] == "--anyh-root" and len(rest) >= 2:
            anyh_root = rest[1]
        elif rest and rest[0].startswith("--anyh-root="):
            anyh_root = rest[0].split("=", 1)[1]
        raise SystemExit(_import_check(anyh_root))

    # Remaining argv is forwarded to upstream eval_robomimic.py
    # Invocation: python anyh_eval_robomimic.py /path/to/AnyH/scripts/eval_robomimic.py --ckpt ...
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: anyh_eval_robomimic.py /path/to/eval_robomimic.py [args...]\n"
            "   or: anyh_eval_robomimic.py --import-check [--anyh-root DIR]"
        )
    script = sys.argv[1]
    sys.argv = [script] + sys.argv[2:]

    # Prefer ANYH_ROOT; fall back to parent of upstream scripts/eval_robomimic.py.
    script_root = os.path.dirname(os.path.dirname(os.path.abspath(script)))
    root = ensure_anyh_root(os.environ.get("ANYH_ROOT") or script_root)
    print(f"anyh_eval: ANYH_ROOT={root}", flush=True)

    import robosuite.macros as macros

    macros.ENABLE_NUMBA = False
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
