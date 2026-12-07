#!/usr/bin/env python3
"""Eval wrapper: disable robosuite numba, then run AnyH scripts/eval_robomimic.py.

Square (NutAssembly) + offscreen rendering is unsafe with numba enabled (robosuite macros TODO).
Must set ENABLE_NUMBA=False before robosuite's jit decorators bind.
"""

from __future__ import annotations

import os
import runpy
import sys


def main() -> None:
    import robosuite.macros as macros

    macros.ENABLE_NUMBA = False

    # Remaining argv is forwarded to upstream eval_robomimic.py
    # Invocation: python anyh_eval_robomimic.py /path/to/AnyH/scripts/eval_robomimic.py --ckpt ... 
    if len(sys.argv) < 2:
        raise SystemExit("usage: anyh_eval_robomimic.py /path/to/eval_robomimic.py [args...]")
    script = sys.argv[1]
    sys.argv = [script] + sys.argv[2:]
    # Ensure AnyH package imports resolve when cwd is the AnyH tree.
    root = os.path.dirname(os.path.dirname(os.path.abspath(script)))
    if root not in sys.path:
        sys.path.insert(0, root)
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
