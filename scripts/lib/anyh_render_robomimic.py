#!/usr/bin/env python3
"""Resumable robomimic image render for AnyH Square (kit wrapper around dataset_states_to_obs).

Why this exists
---------------
Upstream ``scripts/render_robomimic.py`` calls robomimic's ``dataset_states_to_obs``, which opens the
output hdf5 with mode ``"w"`` (always truncates) and keeps one env for the whole dataset. On Square
(NutAssembly) that path can die mid-dataset with:

  TypeError: argument of type 'bool' is not iterable
  (robosuite find_elements / merge_assets)

robosuite 1.4.1 ``macros.py`` documents that numba + NutAssembly + offscreen rendering is unsafe
("BSOD … deterministically"). Disabling numba before any robosuite import avoids the corruption that
surfaces as a bool ``Element.tag`` in ``merge_assets``.

This wrapper:
  * sets ``robosuite.macros.ENABLE_NUMBA = False`` before robosuite loads
  * resumes an existing partial ``image_*.hdf5`` (skips demos that already have image obs)
  * recreates the env every ``--env-refresh`` demos as belt-and-suspenders
  * flushes after each demo so a crash keeps prior work

Usage (kit helper; ``anyh`` is not pip-installed — resolve upstream via ANYH_ROOT /
``--anyh-root``, typically ``$RSP_SRC/AnyH``):

  ANYH_ROOT=/path/to/AnyH python /path/to/anyh_render_robomimic.py \\
    --dataset data/robomimic/square/ph/demo_v141.hdf5 --output_name image_84.hdf5 \\
    --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84 --done_mode 2

  # CI / dry-run (fake upstream layout with anyh/robomimic_compat.py stub):
  python anyh_render_robomimic.py --import-check --anyh-root /tmp/fake_AnyH
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Absolute invocation puts scripts/lib on sys.path[0], not the upstream checkout.
_LIB = os.path.dirname(os.path.abspath(__file__))
if _LIB not in sys.path:
    sys.path.insert(0, _LIB)

from anyh_paths import ensure_anyh_root  # noqa: E402


def _disable_numba() -> None:
    # Must run before robosuite.utils.transform_utils / control_utils apply @jit_decorator.
    import robosuite.macros as macros

    macros.ENABLE_NUMBA = False
    print("anyh_render: robosuite.macros.ENABLE_NUMBA = False (NutAssembly + offscreen)", flush=True)


def _demo_has_images(ep_grp, camera_names) -> bool:
    if "obs" not in ep_grp or "actions" not in ep_grp:
        return False
    n = int(ep_grp["actions"].shape[0])
    if n <= 0:
        return False
    for cam in camera_names:
        key = f"{cam}_image"
        if key not in ep_grp["obs"]:
            return False
        if int(ep_grp["obs"][key].shape[0]) != n:
            return False
    return True


def _write_episode(data_grp, ep, traj, is_robosuite_env, compress, exclude_next_obs):
    import numpy as np

    if ep in data_grp:
        del data_grp[ep]
    ep_data_grp = data_grp.create_group(ep)
    ep_data_grp.create_dataset("actions", data=np.array(traj["actions"]))
    ep_data_grp.create_dataset("states", data=np.array(traj["states"]))
    ep_data_grp.create_dataset("rewards", data=np.array(traj["rewards"]))
    ep_data_grp.create_dataset("dones", data=np.array(traj["dones"]))
    for k in traj["obs"]:
        kwargs = {"compression": "gzip"} if compress else {}
        ep_data_grp.create_dataset(f"obs/{k}", data=np.array(traj["obs"][k]), **kwargs)
        if not exclude_next_obs:
            ep_data_grp.create_dataset(f"next_obs/{k}", data=np.array(traj["next_obs"][k]), **kwargs)
    if is_robosuite_env:
        ep_data_grp.attrs["model_file"] = traj["initial_state_dict"]["model"]
    ep_data_grp.attrs["num_samples"] = traj["actions"].shape[0]
    return int(ep_data_grp.attrs["num_samples"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--output_name", default=None)
    ap.add_argument("--camera_names", nargs="+", default=None)
    ap.add_argument("--camera_height", type=int, default=84)
    ap.add_argument("--camera_width", type=int, default=84)
    ap.add_argument("--done_mode", type=int, default=2)
    ap.add_argument("--n", type=int, default=None, help="optional cap on number of demos")
    ap.add_argument("--shaped", action="store_true")
    ap.add_argument("--copy_rewards", action="store_true")
    ap.add_argument("--copy_dones", action="store_true")
    ap.add_argument("--exclude-next-obs", action="store_true")
    ap.add_argument("--compress", action="store_true")
    ap.add_argument("--env-refresh", type=int, default=25,
                    help="recreate the robosuite env every N newly rendered demos (0 = never)")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore any partial output and start from scratch")
    ap.add_argument(
        "--anyh-root",
        default=None,
        help="Upstream AnyH checkout (default: $ANYH_ROOT / $RSP_ANYH_SRC / cwd)",
    )
    ap.add_argument(
        "--import-check",
        action="store_true",
        help="Resolve ANYH_ROOT, import anyh.robomimic_compat, exit 0 (CI/dry-run; no robosuite)",
    )
    args = ap.parse_args()

    root = ensure_anyh_root(args.anyh_root)
    print(f"anyh_render: ANYH_ROOT={root}", flush=True)

    # AnyH compat shims (mujoco_py / egl_probe) — need upstream on sys.path (not pip-installed).
    import anyh.robomimic_compat  # noqa: F401

    if args.import_check:
        print("anyh_render: import-check ok", flush=True)
        return 0

    if not args.dataset or not args.output_name or not args.camera_names:
        ap.error("--dataset, --output_name, and --camera_names are required unless --import-check")

    _disable_numba()

    import h5py
    import numpy as np
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    from robomimic.scripts.dataset_states_to_obs import extract_trajectory

    dataset = os.path.abspath(args.dataset)
    output_path = os.path.join(os.path.dirname(dataset), args.output_name)
    camera_names = list(args.camera_names)

    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=dataset)
    is_robosuite_env = EnvUtils.is_robosuite_env(env_meta)

    def make_env():
        return EnvUtils.create_env_for_data_processing(
            env_meta=env_meta,
            camera_names=camera_names,
            camera_height=args.camera_height,
            camera_width=args.camera_width,
            reward_shaping=args.shaped,
        )

    with h5py.File(dataset, "r") as f_in:
        demos = list(f_in["data"].keys())
        inds = np.argsort([int(elem[5:]) for elem in demos])
        demos = [demos[i] for i in inds]
        if args.n is not None:
            demos = demos[: args.n]

        if args.fresh and os.path.isfile(output_path):
            bak = output_path + ".bak-fresh"
            os.replace(output_path, bak)
            print(f"anyh_render: moved existing output aside -> {bak}", flush=True)

        resume = os.path.isfile(output_path) and not args.fresh
        f_out = None
        if resume:
            try:
                f_out = h5py.File(output_path, "a")
            except Exception as exc:  # noqa: BLE001 - corrupt partial from a killed writer
                bak = output_path + ".bak-corrupt"
                os.replace(output_path, bak)
                print(f"anyh_render: could not open partial output ({exc}); moved to {bak}, starting fresh", flush=True)
                resume = False
        if f_out is None:
            f_out = h5py.File(output_path, "w")
        if "data" in f_out:
            data_grp = f_out["data"]
        else:
            data_grp = f_out.create_group("data")

        done = []
        todo = []
        for ep in demos:
            if ep in data_grp and _demo_has_images(data_grp[ep], camera_names):
                done.append(ep)
            else:
                todo.append(ep)
        print(
            f"anyh_render: {len(demos)} demos total, {len(done)} already rendered, {len(todo)} remaining -> {output_path}",
            flush=True,
        )

        if not todo:
            # Ensure global metadata is present even on a no-op resume.
            if "mask" in f_in and "mask" not in f_out:
                f_in.copy("mask", f_out)
            total_samples = sum(int(data_grp[ep].attrs.get("num_samples", 0)) for ep in demos if ep in data_grp)
            data_grp.attrs["total"] = total_samples
            env = make_env()
            data_grp.attrs["env_args"] = json.dumps(env.serialize(), indent=4)
            f_out.close()
            print(f"anyh_render: nothing to do ({len(done)}/{len(demos)} complete)", flush=True)
            return 0

        env = make_env()
        print("==== Using environment with the following metadata ====", flush=True)
        print(json.dumps(env.serialize(), indent=4), flush=True)

        rendered_this_run = 0
        for ind, ep in enumerate(todo):
            if args.env_refresh and rendered_this_run > 0 and rendered_this_run % args.env_refresh == 0:
                print(f"anyh_render: refreshing env after {rendered_this_run} new demos", flush=True)
                try:
                    env.env.close()
                except Exception:
                    pass
                env = make_env()

            states = f_in[f"data/{ep}/states"][()]
            initial_state = dict(states=states[0])
            if is_robosuite_env:
                initial_state["model"] = f_in[f"data/{ep}"].attrs["model_file"]
            actions = f_in[f"data/{ep}/actions"][()]
            traj = extract_trajectory(
                env=env,
                initial_state=initial_state,
                states=states,
                actions=actions,
                done_mode=args.done_mode,
            )
            if args.copy_rewards:
                traj["rewards"] = f_in[f"data/{ep}/rewards"][()]
            if args.copy_dones:
                traj["dones"] = f_in[f"data/{ep}/dones"][()]

            n_samples = _write_episode(
                data_grp, ep, traj, is_robosuite_env, args.compress, args.exclude_next_obs
            )
            f_out.flush()
            rendered_this_run += 1
            print(
                f"ep {ind + len(done)}: wrote {n_samples} transitions to group {ep} "
                f"({len(done) + rendered_this_run}/{len(demos)})",
                flush=True,
            )

        if "mask" in f_in and "mask" not in f_out:
            f_in.copy("mask", f_out)
        total_samples = sum(int(data_grp[ep].attrs.get("num_samples", 0)) for ep in demos if ep in data_grp)
        data_grp.attrs["total"] = total_samples
        data_grp.attrs["env_args"] = json.dumps(env.serialize(), indent=4)
        f_out.close()

    # Completeness check
    with h5py.File(dataset, "r") as s, h5py.File(output_path, "r") as r:
        src = set(s["data"].keys())
        out = set(r["data"].keys()) if "data" in r else set()
        missing = sorted(src - out, key=lambda x: int(x[5:]))
        if args.n is not None:
            src_list = sorted(src, key=lambda x: int(x[5:]))[: args.n]
            missing = [e for e in missing if e in src_list]
        bad = [ep for ep in (src & out) if not _demo_has_images(r["data"][ep], camera_names)]
        if missing or bad:
            print(f"anyh_render: INCOMPLETE missing={missing[:5]}{'...' if len(missing)>5 else ''} bad={bad[:5]}", flush=True)
            return 1
    print(f"anyh_render: Wrote {len(demos)} trajectories to {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
