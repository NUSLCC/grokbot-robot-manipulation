#!/usr/bin/env python3
"""Robust robomimic eval for AnyH Square (kit wrapper around upstream eval_robomimic.py).

Why this exists
---------------
Upstream ``scripts/eval_robomimic.py`` keeps one offscreen NutAssembly env for all episodes.
Long horizon rollouts can segfault mid-horizon (MuJoCo/EGL native crash) and leave no JSON,
so the bash driver never reaches ``anyh_report.py``.

This wrapper:
  * sets ``robosuite.macros.ENABLE_NUMBA = False`` before robosuite loads
  * puts the upstream AnyH checkout on ``sys.path`` (``anyh`` is not pip-installed)
  * **resumes** a partial ``--out`` JSON (skips finished episode indices; same ``seed+ep``)
  * flushes the JSON after every episode so a crash keeps prior work
  * recreates the robosuite env every ``--env-refresh`` episodes (default 10)
  * supports ``--import-check`` for CI / dry-run without robosuite

Usage:
  python anyh_eval_robomimic.py /path/to/AnyH/scripts/eval_robomimic.py \\
    --ckpt ... --h 16 --controller fixed --n_episodes 50 --seed 100000 --out h16.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque

_LIB = os.path.dirname(os.path.abspath(__file__))
if _LIB not in sys.path:
    sys.path.insert(0, _LIB)

from anyh_paths import ensure_anyh_root  # noqa: E402


def _import_check(anyh_root: str | None) -> int:
    root = ensure_anyh_root(anyh_root)
    import anyh.robomimic_compat  # noqa: F401

    print(f"anyh_eval: import-check ok ANYH_ROOT={root}", flush=True)
    return 0


def _load_partial(path: str | None) -> list:
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        bak = path + ".bak-corrupt"
        try:
            os.replace(path, bak)
            print(f"anyh_eval: corrupt partial {path} ({exc}); moved to {bak}", flush=True)
        except OSError:
            print(f"anyh_eval: corrupt partial {path} ({exc}); starting fresh", flush=True)
        return []
    eps = data.get("episodes") or []
    if not isinstance(eps, list):
        return []
    print(f"anyh_eval: resume {path} with {len(eps)} episode(s) already done", flush=True)
    return eps


def _write_out(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _run_eval(argv: list[str]) -> int:
    """Run a resumable, env-refreshing eval. ``argv`` is upstream-shaped (script path stripped)."""
    import numpy as np
    import torch

    ap = argparse.ArgumentParser(prog="anyh_eval_robomimic.py")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--h", type=int, default=8, help="execution horizon for --controller fixed")
    ap.add_argument("--controller", choices=["fixed", "dial"], default="fixed")
    ap.add_argument("--latency", type=int, default=0, help="emulated inference delay in control steps")
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="JSON path; resumed/flushed after each episode")
    ap.add_argument(
        "--env-refresh",
        type=int,
        default=int(os.environ.get("EVAL_ENV_REFRESH", "10")),
        help="recreate the robosuite env every N newly run episodes (0 = never; default 10)",
    )
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="ignore any partial --out JSON and start from scratch",
    )
    args = ap.parse_args(argv)

    from anyh.checkpoint import load_policy
    from anyh.deploy import AsyncChunkQueue, LatencyDial

    def make_env(cfg):
        import anyh.robomimic_compat  # noqa: F401
        import robomimic.utils.env_utils as EnvUtils
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.obs_utils as ObsUtils

        cams = list(cfg.task.cameras)
        ObsUtils.initialize_obs_utils_with_obs_specs(
            {"obs": {"low_dim": list(cfg.task.state_keys), "rgb": [f"{k}_image" for k in cams]}}
        )
        meta = FileUtils.get_env_metadata_from_dataset(dataset_path=cfg.task.hdf5)
        kw = meta["env_kwargs"]
        kw["camera_names"] = cams
        kw["camera_heights"] = kw["camera_widths"] = int(cfg.task.image_size)
        kw["camera_depths"] = False
        return EnvUtils.create_env_from_metadata(
            env_meta=meta, render=False, render_offscreen=True, use_image_obs=True
        )

    def to_frame(obs, cfg):
        frame = {
            "state": np.concatenate(
                [np.asarray(obs[k], np.float32).reshape(-1) for k in cfg.task.state_keys]
            )
        }
        for k in cfg.task.cameras:
            img = np.asarray(obs[f"{k}_image"])
            if img.shape[-1] == 3:  # HWC -> CHW
                img = img.transpose(2, 0, 1)
            frame[k] = (
                img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else img.astype(np.float32)
            )
        return frame

    def hold(last):
        a = np.zeros_like(last)
        a[6::7] = last[6::7]
        return a

    def destroy_env(env) -> None:
        if env is None:
            return
        for name in ("close", "reset"):
            fn = getattr(env, name, None)
            if callable(fn) and name == "close":
                try:
                    fn()
                except Exception as exc:  # noqa: BLE001 - best-effort native teardown
                    print(f"anyh_eval: env.close() raised {exc!r}", flush=True)

    policy, cfg = load_policy(args.ckpt, args.device)
    max_steps = args.max_steps or int(cfg.task.max_steps)
    dial = LatencyDial(H_max=policy.H_max)
    n_obs = policy.n_obs_steps

    results = [] if args.fresh else _load_partial(args.out)
    done_ids = {int(e["episode"]) for e in results if isinstance(e, dict) and "episode" in e}
    todo = [ep for ep in range(args.n_episodes) if ep not in done_ids]
    if not todo:
        sr = float(np.mean([1.0 if r.get("success") else 0.0 for r in results])) if results else 0.0
        print(f"anyh_eval: nothing to do ({len(results)}/{args.n_episodes} complete)", flush=True)
        print(f"success rate {sr:.3f} over {len(results)} episodes", flush=True)
        if args.out:
            _write_out(
                args.out,
                {
                    "ckpt": args.ckpt,
                    "controller": args.controller,
                    "h": args.h,
                    "latency": args.latency,
                    "success_rate": sr,
                    "episodes": results,
                },
            )
        return 0

    print(
        f"anyh_eval: {args.n_episodes} episodes total, {len(done_ids)} done, "
        f"{len(todo)} remaining; env-refresh={args.env_refresh}",
        flush=True,
    )

    env = None
    run_since_refresh = 0
    try:
        for ep in todo:
            if env is None or (args.env_refresh > 0 and run_since_refresh >= args.env_refresh):
                if env is not None:
                    print(
                        f"anyh_eval: refreshing env after {run_since_refresh} new episode(s)",
                        flush=True,
                    )
                    destroy_env(env)
                    env = None
                env = make_env(cfg)
                run_since_refresh = 0

            np.random.seed(args.seed + ep)
            obs = env.reset()
            frame = to_frame(obs, cfg)
            history = deque([frame] * n_obs, maxlen=n_obs)
            executor = AsyncChunkQueue(args.latency, hold)
            success, horizons = False, []
            for _ in range(max_steps):
                if executor.needs_request():
                    h = args.h if args.controller == "fixed" else dial(args.latency)
                    batch = {
                        k: torch.from_numpy(np.stack([f[k] for f in history]))[None].to(args.device)
                        for k in frame
                    }
                    chunk = policy.predict_action(batch, h)[0].cpu().numpy()
                    executor.submit(chunk)
                    horizons.append(h)
                obs, _, done, _ = env.step(executor.pop())
                frame = to_frame(obs, cfg)
                history.append(frame)
                if env.is_success()["task"]:
                    success = True
                    break
                if done:
                    break

            row = {
                "episode": ep,
                "success": bool(success),
                "stalls": int(executor.stalls),
                "mean_h": float(np.mean(horizons)) if horizons else float("nan"),
            }
            results.append(row)
            results.sort(key=lambda r: int(r["episode"]))
            run_since_refresh += 1
            mean_h = row["mean_h"]
            print(
                f"episode {ep:3d}  success {int(success)}  stalls {executor.stalls}  "
                f"h {mean_h:.1f}",
                flush=True,
            )
            if args.out:
                sr = float(np.mean([1.0 if r.get("success") else 0.0 for r in results]))
                _write_out(
                    args.out,
                    {
                        "ckpt": args.ckpt,
                        "controller": args.controller,
                        "h": args.h,
                        "latency": args.latency,
                        "success_rate": sr,
                        "episodes": results,
                        "partial": len(results) < args.n_episodes,
                    },
                )
    finally:
        destroy_env(env)

    sr = float(np.mean([1.0 if r.get("success") else 0.0 for r in results])) if results else 0.0
    print(f"success rate {sr:.3f} over {len(results)} episodes", flush=True)
    if args.out:
        _write_out(
            args.out,
            {
                "ckpt": args.ckpt,
                "controller": args.controller,
                "h": args.h,
                "latency": args.latency,
                "success_rate": sr,
                "episodes": results,
            },
        )
    return 0 if len(results) >= args.n_episodes else 1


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

    # Invocation: python anyh_eval_robomimic.py /path/to/eval_robomimic.py --ckpt ...
    # The upstream script path is kept for compatibility with train/anyh_square.sh; we run our
    # own loop (resume + env refresh) instead of runpy on upstream.
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: anyh_eval_robomimic.py /path/to/eval_robomimic.py [args...]\n"
            "   or: anyh_eval_robomimic.py --import-check [--anyh-root DIR]"
        )

    script = sys.argv[1]
    fwd = sys.argv[2:]
    # Allow calling without the upstream script path (flags start with --).
    if script.startswith("-"):
        fwd = sys.argv[1:]
        script_root = os.environ.get("ANYH_ROOT")
    else:
        script_root = os.path.dirname(os.path.dirname(os.path.abspath(script)))

    root = ensure_anyh_root(os.environ.get("ANYH_ROOT") or script_root)
    print(f"anyh_eval: ANYH_ROOT={root}", flush=True)

    import robosuite.macros as macros

    macros.ENABLE_NUMBA = False
    print("anyh_eval: robosuite.macros.ENABLE_NUMBA = False (NutAssembly + offscreen)", flush=True)
    raise SystemExit(_run_eval(fwd))


if __name__ == "__main__":
    main()
