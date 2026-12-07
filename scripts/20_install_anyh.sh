#!/usr/bin/env bash
# 20_install_anyh.sh - AnyH (arXiv 2612.04360): horizon-conditioned action-chunking on the A2A backbone.
# Official code: https://github.com/Enderfga/AnyH (cited on arXiv / https://enderfga.cn/AnyH).
# Env: $RSP_HOME/envs/anyh (uv venv, Python 3.10). Source: $RSP_HOME/src/AnyH @ $ANYH_REF.
# torch from the $TORCH_CUDA index (cu128 default: Ampere / Ada / Blackwell). robomimic 0.3.0 is installed
# with --no-deps (upstream README) so it does not pull mujoco_py; AnyH's robomimic_compat shim covers that.
# Downloads robomimic Square PH demos, renders 84x84 dual-camera images, converts to zarr (SKIP_DATA=1 skips).
set -euo pipefail
source "$(dirname "$0")/lib/common.sh"
clean_python_env; ensure_uv; apply_gpu_selection

SRC="$RSP_SRC/AnyH"; ENV="$RSP_ENVS/anyh"
check_disk_space 25 "$RSP_HOME"
git_sync https://github.com/Enderfga/AnyH.git "$SRC" "$ANYH_REF"
COMMIT="$(git -C "$SRC" rev-parse HEAD)"
SHORT="$(git -C "$SRC" rev-parse --short HEAD)"

[ -x "$ENV/bin/python" ] || uv venv --python "$ANYH_PY" "$ENV"
PY="$ENV/bin/python"
export CC="${CC:-gcc}" CXX="${CXX:-g++}"

log "Installing AnyH requirements + torch ($TORCH_CUDA) into $ENV"
# --torch-backend selects the CUDA wheel index while resolving requirements.txt (torch>=2.1, torchvision>=0.16).
uv pip install --python "$PY" --torch-backend "$TORCH_CUDA" -r "$SRC/requirements.txt"
uv pip install --python "$PY" --no-deps "robomimic==$ANYH_ROBOMIMIC"

select_mujoco_gl "$PY"

log "Verifying imports + CUDA"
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
        print("WARNING: this torch build has no kernels for", tag)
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

prepare_square_data() {
  local zarr="$SRC/data/square_ph_84.zarr" raw="$SRC/data/robomimic/square/ph/demo_v141.hdf5"
  local rendered="$SRC/data/robomimic/square/ph/image_84.hdf5"
  mkdir -p "$SRC/data/robomimic"
  if [ -d "$zarr" ] && [ -f "$rendered" ]; then
    ok "Square zarr already present: $zarr"
    return 0
  fi
  if [ ! -f "$raw" ]; then
    log "Downloading robomimic Square PH raw demos"
    (cd "$SRC" && "$PY" -m robomimic.scripts.download_datasets \
      --tasks square --dataset_types ph --hdf5_types raw --download_dir data/robomimic)
  fi
  [ -f "$raw" ] || die "Square raw demo missing after download: $raw"
  if [ ! -f "$rendered" ]; then
    log "Rendering Square cameras at 84x84 (agentview + wrist); this can take a while"
    (cd "$SRC" && "$PY" scripts/render_robomimic.py --done_mode 2 \
      --dataset data/robomimic/square/ph/demo_v141.hdf5 --output_name image_84.hdf5 \
      --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84)
  fi
  [ -f "$rendered" ] || die "Rendered Square hdf5 missing: $rendered"
  if [ ! -d "$zarr" ]; then
    log "Converting rendered hdf5 -> zarr"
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
