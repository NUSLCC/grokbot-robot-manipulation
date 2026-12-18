#!/usr/bin/env bash
# Isaac Lab 3.0 RL on built-in Franka manipulation tasks, using the EXISTING Isaac env (no syncing/installs).
#   TASK: Isaac-Lift-Franka | Isaac-Reach-Franka | Isaac-Reach-Franka-OSC | Isaac-Open-Drawer-Franka |
#         Isaac-Open-Drawer-Franka-Direct | Isaac-Lift-KukaAllegro | Isaac-Reorient-KukaAllegro   (IDs from release/3.0.0 source)
#   PHYSICS: empty = default (Newton) | isaacsim_physx (Isaac Sim 6.2 PhysX) | other presets shown by `list_envs`
#   RL_LIB: rsl_rl (default, installed by Isaac Lab) | skrl | sb3 | rl_games (only if that extra is installed)
# Runs headless: passes ISAACLAB_HEADLESS_FLAGS (default "--viz none --livestream 0"; Isaac Lab 3.0 rejects --headless).
# PLAY=1 rolls out the latest checkpoint after training. Isaac Lab 3.0's `play` loop is unbounded unless
# `--video` is set (see isaaclab_rl.entrypoints.common.run_playback / video_playback_steps), so this script
# wraps play with PLAY_TIMEOUT (default 180s; 0 = no bound) so headless smoke runs exit and the runner can
# write SUMMARY.md. VIDEO=1 adds `--video --video_length` (native exit after that many steps; needs a
# visualizer — `--viz none` is dropped for the play invocation only) and still keeps PLAY_TIMEOUT as a safety net.
# SKIP_ISAAC=1 skips (exit 77).
set -euo pipefail
source "$(dirname "$0")/../lib/common.sh"; apply_gpu_selection
source "$(dirname "$0")/../lib/isaaclab_env.sh"; isaac_skip_if_requested; isaaclab_wsl_note
: "${TASK:=Isaac-Lift-Franka}"; : "${NUM_ENVS:=1024}"; : "${MAX_ITERS:=1500}"; : "${RL_LIB:=rsl_rl}"
: "${PHYSICS:=}"; : "${SEED:=42}"; : "${PLAY:=1}"; : "${VIDEO:=0}"
: "${PLAY_TIMEOUT:=180}"; : "${VIDEO_LENGTH:=200}"
RUN="$(dirname "$0")/../lib/isaaclab_run.sh"
EXTRA=(); [ -n "$PHYSICS" ] && EXTRA+=("physics=$PHYSICS")
LOG="$RSP_LOGS/isaaclab_${TASK}_$(stamp)"; mkdir -p "$LOG"
log "Training $TASK with $RL_LIB (num_envs=$NUM_ENVS, max_iterations=$MAX_ITERS) - VRAM scales with num_envs/cameras"
gpu_monitor_start "$LOG/gpu_train.csv"
"$RUN" cli train --rl_library "$RL_LIB" --task "$TASK" --num_envs "$NUM_ENVS" --max_iterations "$MAX_ITERS" \
  --seed "$SEED" ${EXTRA[@]+"${EXTRA[@]}"} $ISAACLAB_HEADLESS_FLAGS 2>&1 | tee "$LOG/train.log"
echo "Peak GPU memory (train): $(gpu_monitor_stop) MiB"
# Try to locate the latest rsl_rl run directory for this TASK under the Isaac Lab logs and surface it.
CKDIR=""
if [ -n "${ISAACLAB_PATH:-}" ] && [ -d "$ISAACLAB_PATH/logs/$RL_LIB" ]; then
  root="$ISAACLAB_PATH/logs/$RL_LIB"
  # Prefer the task subfolder when it exists; otherwise fall back to the whole rsl_rl tree.
  for d in "$root/$TASK" "$root"; do
    [ -d "$d" ] || continue
    # Newest directory by mtime among immediate children (Hydra timestamp folders). If none, keep empty.
    cand="$(find "$d" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' 2>/dev/null | sort -nr | sed -n '1s/^[^ ]* //p')"
    if [ -n "$cand" ]; then CKDIR="$cand"; break; fi
  done
fi
[ -n "$CKDIR" ] && ok "Checkpoints: $CKDIR"
if [ "$PLAY" = 1 ]; then
  PARGS=(--rl_library "$RL_LIB" --task "$TASK" --num_envs 32)
  # Play headless flags: keep livestream off. --video is incompatible with --viz none (Isaac Lab 3.0
  # _resolve_video_source), so drop --viz none when recording so play can auto-create a headless visualizer
  # and exit after VIDEO_LENGTH steps. Without --video, keep the caller's ISAACLAB_HEADLESS_FLAGS as-is.
  PLAY_FLAGS="$ISAACLAB_HEADLESS_FLAGS"
  if [ "$VIDEO" = 1 ]; then
    PARGS+=(--video --video_length "$VIDEO_LENGTH")
    PLAY_FLAGS="$(sed -E 's/(^|[[:space:]])--viz(=|[[:space:]])none([[:space:]]|$)/ /g' <<<"$PLAY_FLAGS")"
    PLAY_FLAGS="$(awk '{$1=$1};1' <<<"$PLAY_FLAGS")"
  fi
  if [ "$PLAY_TIMEOUT" != 0 ]; then
    log "Playing latest checkpoint (bounded: PLAY_TIMEOUT=${PLAY_TIMEOUT}s; Isaac Lab play is unbounded without --video)"
  else
    log "Playing latest checkpoint (unbounded; PLAY_TIMEOUT=0 — Ctrl+C to stop, or set VIDEO=1 / PLAY_TIMEOUT)"
  fi
  set +e
  if [ "$PLAY_TIMEOUT" != 0 ]; then
    # shellcheck disable=SC2086
    timeout --kill-after=30 "$PLAY_TIMEOUT" "$RUN" cli play "${PARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} $PLAY_FLAGS 2>&1 | tee "$LOG/play.log"
    play_rc=${PIPESTATUS[0]}
  else
    # shellcheck disable=SC2086
    "$RUN" cli play "${PARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} $PLAY_FLAGS 2>&1 | tee "$LOG/play.log"
    play_rc=${PIPESTATUS[0]}
  fi
  set -e
  case "$play_rc" in
    0)   ok "Play: finished" ;;
    124) ok "Play: stopped after PLAY_TIMEOUT=${PLAY_TIMEOUT}s (Isaac Lab play has no step limit without --video)" ;;
    *)   warn "play failed (rc=$play_rc); pass --checkpoint if Isaac Lab did not find the latest run" ;;
  esac
fi
ok "Logs: $LOG ; Isaac Lab run dirs: \$ISAACLAB_PATH/logs/$RL_LIB/"
