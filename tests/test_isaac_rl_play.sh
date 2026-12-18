#!/usr/bin/env bash
# Isaac Lab RL play bounding: isaaclab_rl_franka.sh must terminate play in headless mode.
# Isaac Lab 3.0 run_playback is unbounded without --video; this kit wraps play with PLAY_TIMEOUT
# and (when VIDEO=1) passes --video --video_length while dropping --viz none.
set -uo pipefail
T="$(cd "$(dirname "$0")" && pwd)"; K="$(cd "$T/.." && pwd)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
export PATH="$T/fake-bin:$PATH" RSP_HOME="$TMP/rsp" RSP_FORCE_WSL=0
source "$K/scripts/lib/common.sh"; source "$K/scripts/lib/results.sh"
set +e
nfail=0
check() { if [ "$2" = "$3" ]; then echo "ok   - $1"; else echo "FAIL - $1: expected '$3', got '$2'"; nfail=$((nfail+1)); fi; }

# --- metric: play status lines from the train script ---
F="$T/fixtures/isaac_rl_kukaallegro.log"
check "fixture metric includes play bounded" "$(extract_metric isaac_rl "$F")" \
  "mean reward 0.38, iter 29, steps/s 45678, cons succ 4, ckpt 20261105-120000, play bounded"
printf '%s\n' 'Mean reward: 1.0' 'Learning iteration 5/10' 'Computation: 100 steps/s' \
  '[ OK ] Play: finished' > "$TMP/play_ok.log"
check "metric: play ok" "$(extract_metric isaac_rl "$TMP/play_ok.log")" "mean reward 1.0, iter 5, steps/s 100, play ok"
printf '%s\n' 'Mean reward: 1.0' 'Learning iteration 5/10' > "$TMP/no_play.log"
check "metric: no play line" "$(extract_metric isaac_rl "$TMP/no_play.log")" "mean reward 1.0, iter 5"

# --- real train script against a fake Isaac Lab CLI (records argv; play can hang) ---
IL="$TMP/IsaacLab"; mkdir -p "$IL/logs/rsl_rl/Isaac-Reach-Franka/run1"; echo 3.0.0 > "$IL/VERSION"; touch "$IL/isaaclab.sh"
cat > "$TMP/fakepy" <<'PY'
#!/usr/bin/env bash
# Emulate `python -m isaaclab <subcommand> ...`
echo "fakepy $*" >> "$FAKEPY_ARGS"
case "$*" in
  *-m\ isaaclab\ train*|*-m\ isaaclab\ train\ *)
    printf 'Learning iteration 0/1\nMean reward: 0.1\nComputation: 1000 steps/s\n'
    exit 0 ;;
  *-m\ isaaclab\ play*|*-m\ isaaclab\ play\ *)
    if [ "${FAKE_PLAY_HANG:-0}" = 1 ]; then
      echo "[INFO] Policy playback is running, press Ctrl+C to exit..."
      sleep 999
      exit 0
    fi
    echo "[INFO] Policy playback is running, press Ctrl+C to exit..."
    exit 0 ;;
esac
exit 0
PY
chmod +x "$TMP/fakepy"

run_rl() {
  env -u PLAY -u VIDEO -u PLAY_TIMEOUT -u VIDEO_LENGTH \
    ISAACLAB_PATH="$IL" ISAACLAB_MODE=python ISAAC_PY="$TMP/fakepy" FAKEPY_ARGS="$TMP/args" \
    RSP_FORCE_WSL=0 "$@" \
    bash "$K/scripts/train/isaaclab_rl_franka.sh" > "$TMP/rl.log" 2>&1
}

: > "$TMP/args"
run_rl TASK=Isaac-Reach-Franka NUM_ENVS=8 MAX_ITERS=1 PLAY=0; rc=$?
check "PLAY=0: exit 0"                    "$rc" 0
check "PLAY=0: train called"              "$(grep -c -- '-m isaaclab train' "$TMP/args")" 1
check "PLAY=0: play not called"           "$(grep -c -- '-m isaaclab play' "$TMP/args")" 0
check "PLAY=0: no play metric"            "$(extract_metric isaac_rl "$TMP/rl.log" | grep -c play || true)" 0

: > "$TMP/args"
run_rl TASK=Isaac-Reach-Franka NUM_ENVS=8 MAX_ITERS=1 PLAY=1 PLAY_TIMEOUT=0; rc=$?
check "PLAY=1 TIMEOUT=0: exit 0"          "$rc" 0
check "PLAY=1: play called"               "$(grep -c -- '-m isaaclab play' "$TMP/args")" 1
check "PLAY=1: headless --viz none"       "$(grep -c -- '--viz none' "$TMP/args")" 2
check "PLAY=1 TIMEOUT=0: play finished"   "$(grep -c 'Play: finished' "$TMP/rl.log")" 1
check "PLAY=1: metric play ok"            "$(extract_metric isaac_rl "$TMP/rl.log" | grep -c 'play ok')" 1

: > "$TMP/args"
FAKE_PLAY_HANG=1 run_rl TASK=Isaac-Reach-Franka NUM_ENVS=8 MAX_ITERS=1 PLAY=1 PLAY_TIMEOUT=1; rc=$?
check "PLAY_TIMEOUT kills hang: exit 0"   "$rc" 0
check "PLAY_TIMEOUT: play was invoked"    "$(grep -c -- '-m isaaclab play' "$TMP/args")" 1
check "PLAY_TIMEOUT: bounded OK line"     "$(grep -c 'Play: stopped after PLAY_TIMEOUT=1s' "$TMP/rl.log")" 1
check "PLAY_TIMEOUT: metric play bounded" "$(extract_metric isaac_rl "$TMP/rl.log" | grep -c 'play bounded')" 1
check "PLAY_TIMEOUT: script continued"    "$(grep -c 'Logs:' "$TMP/rl.log")" 1

: > "$TMP/args"
run_rl TASK=Isaac-Reach-Franka NUM_ENVS=8 MAX_ITERS=1 PLAY=1 PLAY_TIMEOUT=0 VIDEO=1 VIDEO_LENGTH=50; rc=$?
check "VIDEO=1: exit 0"                   "$rc" 0
play_line="$(grep -- '-m isaaclab play' "$TMP/args")"
check "VIDEO=1: --video passed"           "$(grep -c -- '--video' <<<"$play_line")" 1
check "VIDEO=1: --video_length 50"        "$(grep -c -- '--video_length 50' <<<"$play_line")" 1
# train keeps --viz none; play must not (incompatible with --video)
train_line="$(grep -- '-m isaaclab train' "$TMP/args")"
check "VIDEO=1: train still --viz none"   "$(grep -c -- '--viz none' <<<"$train_line")" 1
check "VIDEO=1: play drops --viz none"    "$(grep -c -- '--viz none' <<<"$play_line")" 0
check "VIDEO=1: play keeps livestream 0"  "$(grep -c -- '--livestream 0' <<<"$play_line")" 1

echo
if [ "$nfail" -eq 0 ]; then echo "ALL PASS"; else echo "$nfail FAILED"; fi
exit "$nfail"
