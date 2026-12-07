#!/usr/bin/env bash
# 20_install_anyh.sh - AnyH (arXiv 2612.04360): horizon-conditioned action-chunking on the A2A backbone.
# Official code: https://github.com/Enderfga/AnyH (cited on arXiv / https://enderfga.cn/AnyH).
# Env: $RSP_HOME/envs/anyh (uv venv, Python 3.10). Source: $RSP_HOME/src/AnyH @ $ANYH_REF.
# torch is installed explicitly from the $TORCH_CUDA index (cu128 default) so Ada (sm_89) / Blackwell
# (sm_120) kernels are present; a bare requirements.txt resolve has been seen to warn "no sm_89, fall
# back to sm_86" on RTX 4090. robomimic 0.3.0 is installed with --no-deps (upstream README).
# Downloads robomimic Square PH demos, renders 84x84 dual-camera images (resumable; numba off), converts
# to zarr (SKIP_DATA=1 skips).
set -euo pipefail
source "$(dirname "$0")/lib/common.sh"
clean_python_env; ensure_uv; apply_gpu_selection

SRC="$RSP_SRC/AnyH"; ENV="$RSP_ENVS/anyh"
RENDER_PY="$RSP_KIT_DIR/scripts/lib/anyh_render_robomimic.py"
check_disk_space 25 "$RSP_HOME"
git_sync https://github.com/Enderfga/AnyH.git "$SRC" "$ANYH_REF"
COMMIT="$(git -C "$SRC" rev-parse HEAD)"
SHORT="$(git -C "$SRC" rev-parse --short HEAD)"

[ -x "$ENV/bin/python" ] || uv venv --python "$ANYH_PY" "$ENV"
PY="$ENV/bin/python"
export CC="${CC:-gcc}" CXX="${CXX:-g++}"

log "Installing torch==$ANYH_TORCH / torchvision==$ANYH_TORCHVISION ($TORCH_CUDA) into $ENV"
uv pip install --python "$PY" --torch-backend "$TORCH_CUDA" \
  "torch==$ANYH_TORCH" "torchvision==$ANYH_TORCHVISION"
# Remaining deps from upstream requirements (skip torch pins so we keep the CUDA wheel above).
REQ_FILTERED="$(mktemp)"
grep -vE '^(torch|torchvision)([=<[:space:]]|$)' "$SRC/requirements.txt" > "$REQ_FILTERED" || true
uv pip install --python "$PY" -r "$REQ_FILTERED"
rm -f "$REQ_FILTERED"
uv pip install --python "$PY" --no-deps "robomimic==$ANYH_ROBOMIMIC"

select_mujoco_gl "$PY"

log "Verifying imports + CUDA (arch list must include this GPU)"
"$PY" - <<PY
import os, sys
sys.path.insert(0, "$SRC")
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu ok:", torch.cuda.is_available(),
      "MUJOCO_GL", os.environ.get("MUJOCO_GL"))
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list()
    print("gpu capability", cap, "| torch arch list", archs)
    tag = f"sm_{cap[0]}{cap[1]}"
    if tag not in archs:
        # Soft fallback to an older sm_* often "works" but is the wrong wheel for Ada/Blackwell.
        raise SystemExit(
            f"ERROR: this torch build has no kernels for {tag} (arch list: {archs}). "
            f"Reinstall with TORCH_CUDA=$TORCH_CUDA torch==$ANYH_TORCH from the CUDA index "
            f"(see scripts/20_install_anyh.sh)."
        )
    (torch.ones(8, device="cuda") * 2).sum().item()
    print("cuda kernel launch ok")
import anyh, anyh.robomimic_compat  # noqa: F401
import robomimic, robosuite, mujoco
print("anyh import ok | robomimic", getattr(robomimic, "__version__", "?"),
      "| robosuite", getattr(robosuite, "__version__", "?"), "| mujoco", mujoco.__version__)
print("AnyH upstream commit $COMMIT")
PY

# Upstream unit tests are CPU-only and catch horizon addressing / prefix masking regressions.
if [ "${SKIP_UPSTREAM_TESTS:-0}" != 1 ]; then
  log "Running upstream tests/test_anyh.py (CPU)"
  (cd "$SRC" && "$PY" -m pytest -q tests/test_anyh.py) || warn "upstream pytest failed (non-fatal for install)"
fi

square_render_complete() {
  # 0 = rendered hdf5 has every source demo with camera images; 1 = missing/incomplete.
  local raw="$1" rendered="$2"
  [ -f "$rendered" ] || return 1
  "$PY" - "$raw" "$rendered" <<'PY'
import sys, h5py
raw, out = sys.argv[1], sys.argv[2]
cams = ["agentview_image", "robot0_eye_in_hand_image"]
with h5py.File(raw, "r") as s, h5py.File(out, "r") as r:
    if "data" not in r:
        raise SystemExit(1)
    for ep in s["data"].keys():
        if ep not in r["data"]:
            raise SystemExit(1)
        g = r["data"][ep]
        if "obs" not in g or "actions" not in g:
            raise SystemExit(1)
        n = int(g["actions"].shape[0])
        for c in cams:
            if c not in g["obs"] or int(g["obs"][c].shape[0]) != n:
                raise SystemExit(1)
raise SystemExit(0)
PY
}

prepare_square_data() {
  local zarr="$SRC/data/square_ph_84.zarr" raw="$SRC/data/robomimic/square/ph/demo_v141.hdf5"
  local rendered="$SRC/data/robomimic/square/ph/image_84.hdf5"
  local rebuilt_images=0
  mkdir -p "$SRC/data/robomimic"
  if [ -f "$raw" ] && [ -d "$zarr" ] && square_render_complete "$raw" "$rendered"; then
    ok "Square zarr already present: $zarr"
    return 0
  fi
  if [ ! -f "$raw" ]; then
    log "Downloading robomimic Square PH raw demos (can be slow on a weak link)"
    (cd "$SRC" && "$PY" -m robomimic.scripts.download_datasets \
      --tasks square --dataset_types ph --hdf5_types raw --download_dir data/robomimic)
  fi
  [ -f "$raw" ] || die "Square raw demo missing after download: $raw"

  if ! square_render_complete "$raw" "$rendered"; then
    if [ -f "$rendered" ]; then
      warn "Partial/incomplete $rendered detected; resuming render (numba disabled, will not truncate finished demos)"
    else
      log "Rendering Square cameras at 84x84 (agentview + wrist); resumable, numba off — this can take a while"
    fi
    # Kit wrapper: ENABLE_NUMBA=False + resume partial hdf5. Upstream render_robomimic.py always truncates.
    (cd "$SRC" && "$PY" "$RENDER_PY" --done_mode 2 \
      --dataset data/robomimic/square/ph/demo_v141.hdf5 --output_name image_84.hdf5 \
      --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84)
    rebuilt_images=1
  fi
  square_render_complete "$raw" "$rendered" || die "Rendered Square hdf5 still incomplete: $rendered"

  # Rebuild zarr whenever images were (re)rendered so a zarr made from an older partial file is not kept.
  if [ ! -d "$zarr" ] || [ "$rebuilt_images" = 1 ]; then
    log "Converting rendered hdf5 -> zarr"
    rm -rf "$zarr"
    (cd "$SRC" && "$PY" scripts/convert_robomimic.py --hdf5 data/robomimic/square/ph/image_84.hdf5 \
      --out data/square_ph_84.zarr)
  fi
  [ -d "$zarr" ] || die "Square zarr missing after convert: $zarr"
  ok "Square data ready: $zarr"
}

if [ "${SKIP_DATA:-0}" = 1 ]; then
  warn "SKIP_DATA=1: not downloading/rendering Square demos (train/anyh_square.sh will need them)"
else
  prepare_square_data
fi

ok "AnyH env: $ENV ; src: $SRC @$SHORT ; commit $COMMIT"
