#!/usr/bin/env bash
# Train + multi-horizon eval for AnyH on robomimic Square (paper Table 2 / official configs/square.yaml).
# Core claim: one checkpoint is rolled out at several execution horizons h (menu + optional off-menu).
#
# Env vars (runner overrides these for QUICK=1):
#   EPOCHS=300 STEPS_PER_EPOCH=250 BATCH=32 SEED=42
#   HORIZONS=2,4,8,11,16,32   # 11 is off-menu (never in train menu); paper Fig. 3
#   N_EPISODES=50             # paper tables use 300; 50 fits a single-GPU validation pass
#   EVAL_SEED=100000          # upstream eval default
#   EVAL_ONLY=1               # skip training; evaluate newest (or CKPT=) checkpoint
#   CKPT=/path/epoch_XXXX.pt
#   OUT_DIR=...               # training output (default under $RSP_CKPT/anyh_square-<stamp>)
#   TRAIN_SPECIALIST=1        # also train a fixed-horizon specialist (horizon_menu=[SPECIALIST_H])
#   SPECIALIST_H=8            # paper's peak menu horizon on Square
#   DEVICE=cuda:0
set -euo pipefail
source "$(dirname "$0")/../lib/common.sh"
clean_python_env; apply_gpu_selection

SRC="$RSP_SRC/AnyH"; ENV="$RSP_ENVS/anyh"; PY="$ENV/bin/python"
[ -x "$PY" ] || die "Run scripts/20_install_anyh.sh first"
[ -d "$SRC" ] || die "AnyH source missing at $SRC"
CFG="$SRC/configs/square.yaml"
[ -f "$CFG" ] || die "Missing $CFG"
ZARR="$SRC/data/square_ph_84.zarr"
[ -d "$ZARR" ] || die "Square zarr missing ($ZARR). Re-run scripts/20_install_anyh.sh (without SKIP_DATA=1)"

: "${EPOCHS:=300}"; : "${STEPS_PER_EPOCH:=250}"; : "${BATCH:=32}"; : "${SEED:=42}"
: "${HORIZONS:=2,4,8,11,16,32}"; : "${N_EPISODES:=50}"; : "${EVAL_SEED:=100000}"
: "${EVAL_ONLY:=0}"; : "${DEVICE:=cuda:0}"; : "${TRAIN_SPECIALIST:=0}"; : "${SPECIALIST_H:=8}"
: "${SAVE_EVERY:=50}"

COMMIT="$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo unknown)"
SHORT="$(git -C "$SRC" rev-parse --short HEAD 2>/dev/null || echo unknown)"
STAMP="$(stamp)"
OUT_DIR="${OUT_DIR:-$RSP_CKPT/anyh_square-$STAMP}"
EVAL_DIR="${EVAL_DIR:-$RSP_LOGS/anyh_eval_$STAMP}"
mkdir -p "$OUT_DIR" "$EVAL_DIR"

select_mujoco_gl "$PY"
# Upstream ``anyh`` is not pip-installed. Replace ambient PYTHONPATH (do not append — can leak
# system dist-packages from an interactive shell) with only the pinned checkout.
export ANYH_ROOT="$SRC"
export PYTHONPATH="$SRC"

# Resolve device: fall back to CPU only when CUDA is unavailable (smoke / CI without GPU).
DEVICE="$("$PY" -c "import torch; d='$DEVICE'; print(d if torch.cuda.is_available() or not d.startswith('cuda') else 'cpu')")"
log "AnyH Square  commit=$SHORT  device=$DEVICE  epochs=$EPOCHS  horizons=$HORIZONS  n_episodes=$N_EPISODES  seed=$SEED"
log "out_dir=$OUT_DIR  eval_dir=$EVAL_DIR  ANYH_ROOT=$ANYH_ROOT"

find_ckpt() {
  local root="$1" c=""
  [ -d "$root" ] || return 0
  c="$(find "$root" -maxdepth 1 -type f -name 'epoch_*.pt' -printf '%f\n' 2>/dev/null | sort | tail -n1)"
  [ -n "$c" ] && echo "$root/$c"
}

train_one() {
  local out="$1"; shift
  log "Training -> $out${*:+ ($*)}"
  mkdir -p "$out"
  (cd "$SRC" && "$PY" scripts/train.py --config configs/square.yaml \
    "task.zarr=data/square_ph_84.zarr" \
    "task.hdf5=data/robomimic/square/ph/image_84.hdf5" \
    "train.out_dir=$out" \
    "train.device=$DEVICE" \
    "train.seed=$SEED" \
    "train.epochs=$EPOCHS" \
    "train.steps_per_epoch=$STEPS_PER_EPOCH" \
    "train.batch_size=$BATCH" \
    "train.save_every=$SAVE_EVERY" \
    "$@")
}

eval_horizons() {
  local ckpt="$1" tag="$2" horizons_csv="$3"
  local h out_jsons=()
  local -a hs=()
  IFS=',' read -r -a hs <<<"$horizons_csv"
  for h in "${hs[@]}"; do
    h="$(echo "$h" | tr -d '[:space:]')"
    [ -n "$h" ] || continue
    local jf="$EVAL_DIR/${tag}_h${h}.json"
    log "Eval $tag at h=$h ($N_EPISODES episodes) -> $jf"
    # anyh_eval_robomimic.py: ANYH_ROOT on sys.path + disable robosuite numba for NutAssembly.
    (cd "$SRC" && ANYH_ROOT="$SRC" "$PY" "$RSP_KIT_DIR/scripts/lib/anyh_eval_robomimic.py" \
      "$SRC/scripts/eval_robomimic.py" --ckpt "$ckpt" --h "$h" --controller fixed \
      --n_episodes "$N_EPISODES" --seed "$EVAL_SEED" --device "$DEVICE" --out "$jf")
    out_jsons+=("$jf")
  done
  # Metric lines go to the step log (results.sh greps "AnyH METRIC ...").
  "$PY" "$RSP_KIT_DIR/scripts/lib/anyh_report.py" \
    --task square --seed "$SEED" --epochs "$EPOCHS" --commit "$COMMIT" --paper-table2 \
    --eval-json "${out_jsons[@]}"
}

gpu_monitor_start "$RSP_LOGS/anyh_square_${STAMP}.gpu.csv"

CK=""
if [ "$EVAL_ONLY" = 1 ]; then
  if [ -n "${CKPT:-}" ] && [ -f "$CKPT" ]; then
    CK="$CKPT"
  else
    CK="$(find_ckpt "$OUT_DIR")"
    if [ -z "$CK" ]; then
      # Prefer the newest anyh_square-* run under checkpoints.
      local_root="$(ls -1dt "$RSP_CKPT"/anyh_square-* 2>/dev/null | head -n1 || true)"
      [ -n "$local_root" ] && CK="$(find_ckpt "$local_root")"
    fi
  fi
  [ -n "$CK" ] && [ -f "$CK" ] || die "EVAL_ONLY=1 but no checkpoint found (set CKPT=/path/epoch_XXXX.pt)"
  ok "EVAL_ONLY: using $CK"
else
  train_one "$OUT_DIR"
  CK="$(find_ckpt "$OUT_DIR")"
  [ -n "$CK" ] && [ -f "$CK" ] || die "Training finished but no epoch_*.pt under $OUT_DIR"
  ok "Checkpoints: $OUT_DIR (using $CK)"
fi

echo "AnyH upstream commit $COMMIT"
eval_horizons "$CK" "anyh" "$HORIZONS"

if [ "$TRAIN_SPECIALIST" = 1 ]; then
  SPEC_OUT="${SPEC_OUT:-$RSP_CKPT/anyh_specialist_h${SPECIALIST_H}-$STAMP}"
  log "Training fixed-horizon specialist horizon_menu=[$SPECIALIST_H] -> $SPEC_OUT"
  if [ "$EVAL_ONLY" != 1 ]; then
    train_one "$SPEC_OUT" "model.horizon_menu=[$SPECIALIST_H]"
  fi
  SPEC_CK="$(find_ckpt "$SPEC_OUT")"
  [ -n "$SPEC_CK" ] && [ -f "$SPEC_CK" ] || die "Specialist checkpoint missing under $SPEC_OUT"
  ok "Specialist checkpoint: $SPEC_CK"
  echo "AnyH SPECIALIST fixed h=$SPECIALIST_H (compare to paper Table 2 Spec column)"
  eval_horizons "$SPEC_CK" "spec_h${SPECIALIST_H}" "$SPECIALIST_H"
fi

echo "Peak GPU memory: $(gpu_monitor_stop) MiB"
ok "AnyH Square done (commit=$SHORT, ckpt=$CK, eval=$EVAL_DIR)"
