#!/usr/bin/env python3
"""Resolve the upstream AnyH checkout and put it on ``sys.path``.

Kit helpers live under this repo's ``scripts/lib/``; the ``anyh`` package lives in the
pinned upstream clone (``$RSP_SRC/AnyH`` by default). Running
``python /path/to/kit/scripts/lib/anyh_render_robomimic.py`` puts the *kit* lib dir on
``sys.path[0]``, not the upstream tree — even when cwd is the checkout — so helpers must
call ``ensure_anyh_root()`` before ``import anyh``.

Resolution order:
  1. ``--anyh-root`` / explicit argument
  2. ``ANYH_ROOT`` or ``RSP_ANYH_SRC`` env
  3. cwd / parents that contain ``anyh/robomimic_compat.py``
"""

from __future__ import annotations

import os
import sys
from typing import Optional


def looks_like_anyh_root(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "anyh", "robomimic_compat.py")) and os.path.isfile(
        os.path.join(path, "anyh", "__init__.py")
    )


def find_anyh_root(explicit: Optional[str] = None) -> str:
    candidates = []
    if explicit:
        candidates.append(explicit)
    for key in ("ANYH_ROOT", "RSP_ANYH_SRC"):
        val = os.environ.get(key)
        if val:
            candidates.append(val)
    cwd = os.getcwd()
    candidates.append(cwd)
    # Walk parents of cwd (in case we were started in data/ or scripts/).
    parent = cwd
    for _ in range(6):
        parent = os.path.dirname(parent)
        if not parent or parent == candidates[-1]:
            break
        candidates.append(parent)

    seen = set()
    for raw in candidates:
        path = os.path.abspath(os.path.expanduser(raw))
        if path in seen:
            continue
        seen.add(path)
        if looks_like_anyh_root(path):
            return path
    raise FileNotFoundError(
        "Cannot locate upstream AnyH checkout (need anyh/robomimic_compat.py). "
        "Set ANYH_ROOT=/path/to/AnyH (the git clone under $RSP_SRC/AnyH) or pass --anyh-root."
    )


def ensure_anyh_root(explicit: Optional[str] = None) -> str:
    """Insert upstream root at front of sys.path; return the absolute root."""
    root = find_anyh_root(explicit)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    os.environ["ANYH_ROOT"] = root
    return root


def sanitize_environ_pythonpath(root: str) -> None:
    """Replace ambient PYTHONPATH with only the upstream root (no system dist-packages leak)."""
    os.environ["PYTHONPATH"] = root
    os.environ["ANYH_ROOT"] = root


if __name__ == "__main__":
    # Smoke: ANYH_ROOT must point at a real or fake checkout.
    try:
        r = ensure_anyh_root()
    except FileNotFoundError as e:
        print("FAIL:", e)
        raise SystemExit(1)
    print("anyh_root", r)
    import anyh  # noqa: F401
    import anyh.robomimic_compat  # noqa: F401

    print("import ok", anyh.__file__)
