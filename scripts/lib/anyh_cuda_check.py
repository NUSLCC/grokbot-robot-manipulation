#!/usr/bin/env python3
"""CUDA arch compatibility for AnyH install smoke (no GPU required to unit-test).

Official PyTorch wheels often omit exact Ada ``sm_89`` SASS and instead ship same-major
lower-minor SASS (e.g. ``sm_86``) plus optional ``compute_*`` PTX. A GPU can run:

* exact ``sm_{major}{minor}`` SASS when present
* same-major SASS with minor <= device minor (binary-compatible within a CUDA major)
* ``compute_*`` PTX whose virtual arch is <= device capability (JIT)

It cannot run higher-major SASS/PTX. Call ``assert_torch_cuda_ok()`` for the install
guard: compatibility first, then a tiny CUDA matmul as the real functional check.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple


def parse_arch(tag: str) -> Optional[Tuple[int, int]]:
    """Parse 'sm_86' / 'sm_120' / 'compute_120' -> (major, minor). None if unknown."""
    m = re.match(r"^(?:sm|compute)_(\d+)$", tag.strip().lower())
    if not m:
        return None
    digits = m.group(1)
    if len(digits) == 2:  # sm_75, sm_86, sm_89, sm_90
        return int(digits[0]), int(digits[1])
    if len(digits) == 3:  # sm_100, sm_120
        return int(digits[:2]), int(digits[2])
    return None


def format_sm(cap: Tuple[int, int]) -> str:
    maj, minor = cap
    return f"sm_{maj}{minor}"


def arch_compatible(device: Tuple[int, int], archs: Sequence[str]) -> Tuple[bool, str]:
    """Return (ok, detail). ok if any arch in archs can run on device capability."""
    dmaj, dmin = device
    device_tag = format_sm(device)

    parsed: List[Tuple[str, int, int]] = []
    for a in archs:
        p = parse_arch(a)
        if p is not None:
            parsed.append((a, p[0], p[1]))

    # 1) Exact SASS
    for a, maj, minor in parsed:
        if a.startswith("sm_") and (maj, minor) == (dmaj, dmin):
            return True, f"exact {a}"

    # 2) Same-major SASS with minor <= device minor (e.g. sm_86 on sm_89 Ada)
    same_major = [
        (a, maj, minor)
        for a, maj, minor in parsed
        if a.startswith("sm_") and maj == dmaj and minor <= dmin
    ]
    if same_major:
        best = max(same_major, key=lambda x: x[2])
        return True, f"compatible SASS {best[0]} for device {device_tag}"

    # 3) PTX compute_* with capability <= device
    ptx = [
        (a, maj, minor)
        for a, maj, minor in parsed
        if a.startswith("compute_") and (maj < dmaj or (maj == dmaj and minor <= dmin))
    ]
    if ptx:
        best = max(ptx, key=lambda x: (x[1], x[2]))
        return True, f"compatible PTX {best[0]} for device {device_tag}"

    return False, f"no compatible arch for device {device_tag} in {list(archs)}"


def assert_torch_cuda_ok() -> None:
    """Print torch/CUDA info; raise SystemExit only when nothing compatible exists."""
    import torch

    print(
        "torch",
        torch.__version__,
        "cuda",
        torch.version.cuda,
        "gpu ok:",
        torch.cuda.is_available(),
    )
    if not torch.cuda.is_available():
        print("CUDA not available in this env (CPU-only smoke); skipping GPU arch check")
        return

    cap = torch.cuda.get_device_capability(0)
    archs = list(torch.cuda.get_arch_list())
    print("gpu capability", cap, "| torch arch list", archs)
    ok, detail = arch_compatible(cap, archs)
    print("arch compatibility:", detail)
    if not ok:
        raise SystemExit(
            f"ERROR: this torch build has no kernels compatible with {format_sm(cap)} "
            f"(arch list: {archs}). Reinstall torch from the CUDA index (TORCH_CUDA / "
            f"scripts/20_install_anyh.sh)."
        )
    # Functional check: tiny matmul (covers SASS fallback / PTX JIT)
    a = torch.randn(64, 64, device="cuda")
    b = torch.randn(64, 64, device="cuda")
    float((a @ b).sum().item())
    print("cuda matmul ok")


if __name__ == "__main__":
    cases = [
        ((8, 9), ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120", "compute_120"], True),
        ((8, 9), ["sm_89"], True),
        ((8, 9), ["sm_90", "sm_100"], False),
        ((8, 9), ["compute_80", "sm_70"], True),
        ((12, 0), ["sm_120", "compute_120"], True),
        ((12, 0), ["sm_90"], False),
        ((8, 6), ["sm_80", "sm_86"], True),
    ]
    failed = 0
    for cap, archs, expect in cases:
        ok, detail = arch_compatible(cap, archs)
        status = "ok" if ok == expect else "FAIL"
        if ok != expect:
            failed += 1
        print(f"{status}: cap={cap} archs={archs} -> {ok} ({detail})")
    raise SystemExit(failed)
