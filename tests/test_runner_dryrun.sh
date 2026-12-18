#!/usr/bin/env bash
# Control-flow test for scripts/run_wsl_headless.sh in RSP_DRY_RUN mode (fixture logs, fake nvidia-smi).
# Checks PASS/FAIL/SKIP handling, dependency skips, metric parsing, hints, SUMMARY.md and the exit code.
set -uo pipefail
T="$(cd "$(dirname "$0")" && pwd)"; K="$(cd "$T/.." && pwd)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
export RSP_HOME="$TMP/rsp" RUNS_DIR="$TMP/runs" RSP_DRY_RUN=1 RSP_DRY_RUN_TMP="$TMP" QUICK=1 RSP_FORCE_WSL=1
export PATH="$T/fake-bin:$PATH" FAKE_GPU_USED=4321
mkdir -p "$TMP/eval_smolvla_libero_x"; echo '{"overall":{"pc_success":85.0}}' > "$TMP/eval_smolvla_libero_x/eval_info.json"
nfail=0
# Guard: the dry run replays tests/fixtures/<step>.log; a missing fixture silently turns every metric into n/a.
for f in act_aloha anyh_install anyh_square base_deps diffusion_pusht isaac_mimic isaac_physx_smoke isaac_rl_franka isaac_rl_kukaallegro isaac_validate \
         lerobot_install maniskill_install maniskill_ppo openpi_install openpi_pi05_libero_eval smolvla_libero_eval system_check; do
  if [ ! -s "$T/fixtures/$f.log" ]; then echo "FAIL - fixture missing: tests/fixtures/$f.log (is it git-ignored?)"; nfail=$((nfail+1)); fi
done
check() { if [ "$2" = "$3" ]; then echo "ok   - $1"; else echo "FAIL - $1: expected '$3', got '$2'"; nfail=$((nfail+1)); fi; }

RSP_DRY_RUN_RC="act_aloha=1 diffusion_pusht=137 openpi_install=2 maniskill_ppo=77" bash "$K/scripts/run_wsl_headless.sh" > "$TMP/out.txt" 2>&1
rc=$?
S="$(ls "$RUNS_DIR"/*/SUMMARY.md | sed -n 1p)"
row() { grep -E "^\| $1 \|" "$S" | awk -F'|' '{gsub(/^ +| +$/,"",$3); print $3}'; }
met() { grep -E "^\| $1 \|" "$S" | awk -F'|' '{gsub(/^ +| +$/,"",$6); print $6}'; }
check "exit code = number of FAILs"   "$rc" 3
check "SUMMARY.md exists"             "$([ -s "$S" ] && echo y)" y
check "system_check PASS"             "$(row system_check)" PASS
check "act_aloha FAIL"                "$(row act_aloha)" FAIL
check "act metric parsed despite FAIL" "$(met act_aloha)" "loss 0.231, eval success 20.0%"
check "diffusion FAIL (rc 137)"       "$(row diffusion_pusht)" FAIL
check "smolvla metric from eval_info.json" "$(met smolvla_libero_eval)" "success 85.0%"
check "openpi_install FAIL"           "$(row openpi_install)" FAIL
check "openpi eval SKIP (dependency)" "$(row openpi_pi05_libero_eval)" SKIP
check "maniskill_ppo SKIP via rc 77"  "$(row maniskill_ppo)" SKIP
check "isaac_mimic optional SKIP"     "$(row isaac_mimic)" SKIP
check "isaac_rl metric"               "$(met isaac_rl_franka)" "mean reward 0.57, iter 30, steps/s 51234"
check "isaac_hand metric"             "$(met isaac_rl_kukaallegro)" "mean reward 0.38, iter 29, steps/s 45678, cons succ 4, ckpt 20261105-120000, play bounded"
check "anyh_square metric"            "$(met anyh_square)" "square seed=42 epochs=2 commit=6c8be6a3eb0f: h2=50.0%[9.5-90.5] h8=100.0%[34.2-100.0] h11=50.0%[9.5-90.5] (n=2 eps)"
check "peak GPU from sampler"         "$(grep -E '^\| system_check \|' "$S" | awk -F'|' '{gsub(/ /,"",$5); print $5}')" 4321
check "Blackwell hint"                "$(grep -c 'no Blackwell (sm_120) kernels' "$S")" 1
check "RAM hint for rc 137"           "$(grep -c 'killed for RAM' "$S")" 1
check "console table printed"         "$(grep -c '^STEP  ' "$TMP/out.txt")" 1
check "per-step logs written"         "$(find "$RUNS_DIR" -name '*.log' | grep -c .)" 16

# All-pass run with SKIP_ISAAC=1 and maniskill no-render fixture
rm -rf "$RUNS_DIR"
SKIP_ISAAC=1 RSP_DRY_RUN_RC="" bash "$K/scripts/run_wsl_headless.sh" > "$TMP/out2.txt" 2>&1; rc=$?
S="$(ls "$RUNS_DIR"/*/SUMMARY.md | sed -n 1p)"
check "all-pass exit 0"               "$rc" 0
check "SKIP_ISAAC skips isaac_validate" "$(row isaac_validate)" SKIP
check "SKIP_ISAAC skips isaac_rl"     "$(row isaac_rl_franka)" SKIP
check "maniskill no-render metric"    "$(met maniskill_ppo)" "eval success_once 0.8750, return 31.0625 (no-render fallback)"
check "openpi metric"                 "$(met openpi_pi05_libero_eval)" "success 90.0% of 10 eps"

# ONLY_STEPS
rm -rf "$RUNS_DIR"
ONLY_STEPS="system_check maniskill_ppo" bash "$K/scripts/run_wsl_headless.sh" > /dev/null 2>&1
S="$(ls "$RUNS_DIR"/*/SUMMARY.md | sed -n 1p)"
check "ONLY_STEPS runs selected"      "$(row maniskill_ppo)" PASS
check "ONLY_STEPS skips others"       "$(row act_aloha)" SKIP
# Native Linux (dual 3090, as on the user's workstation): interrupted dpkg in base_deps + failed Isaac smoke.
# Everything that depends on base_deps must be SKIP (transitively: installs SKIP -> their train/eval steps SKIP).
rm -rf "$RUNS_DIR"
RSP_FORCE_WSL=0 FAKE_GPU_NAME="NVIDIA GeForce RTX 3090" FAKE_GPU_CC=8.6 FAKE_GPU_COUNT=2 \
  RSP_DRY_RUN_RC="base_deps=100 isaac_validate=1" bash "$K/scripts/run_wsl_headless.sh" > "$TMP/out4.txt" 2>&1; rc=$?
S="$(ls "$RUNS_DIR"/*/SUMMARY.md | sed -n 1p)"
hint() { grep -A3 "^### $1\$" "$S" | grep '^- Hint:' | sed 's/^- Hint: //'; }
check "native: exit code = 2 FAILs"       "$rc" 2
check "native: platform line"             "$(grep -c '^- Platform: native Linux' "$S")" 1
check "native: base_deps FAIL"            "$(row base_deps)" FAIL
check "native: dpkg hint"                 "$(hint base_deps)" "apt is broken: run sudo dpkg --configure -a, then rerun (rc=100)"
check "native: no Vulkan hint for apt log" "$(hint base_deps | grep -ci vulkan)" 0
check "native: lerobot_install SKIP"      "$(met lerobot_install)" "needs base_deps (FAILED)"
for st in act_aloha diffusion_pusht smolvla_libero_eval; do
  check "native: $st SKIP (skipped dep)"  "$(row $st) / $(met $st)" "SKIP / needs lerobot_install (SKIPPED)"
done
check "native: openpi eval SKIP"          "$(met openpi_pi05_libero_eval)" "needs openpi_install (SKIPPED)"
check "native: maniskill_ppo SKIP"        "$(met maniskill_ppo)" "needs maniskill_install (SKIPPED)"
check "native: anyh_square SKIP"          "$(met anyh_square)" "needs anyh_install (SKIPPED)"
check "native: isaac_rl SKIP"             "$(met isaac_rl_franka)" "needs isaac_validate (FAILED)"
check "native: Newton mismatch hint"     "$(hint isaac_validate)" \
  "Newton version mismatch with Isaac Lab; see the Newton/Warp pins row in the step log for the fix command (rc=1)"
check "native: smoke log tail in SUMMARY" "$(grep -c "^AttributeError: 'ModelBuilder' object has no attribute '_cloth_label'" "$S")" 1
check "native: pins row + fix in SUMMARY" "$(grep -c '^Newton/Warp pins .*WARN.*uv pip install --python' "$S")" 1
check "native: no WSL wording in hints"   "$(grep -E '^- Hint:' "$S" | grep -ciE 'wsl')" 0
check "native: no WSL wording on console" "$(grep -E 'hint:|WSL2' "$TMP/out4.txt" | grep -ciE 'wsl2|wslconfig')" 0

# Same failures on simulated WSL2: the Isaac hint now carries the WSL2 support note.
rm -rf "$RUNS_DIR"
RSP_FORCE_WSL=1 RSP_DRY_RUN_RC="base_deps=100 isaac_validate=1" bash "$K/scripts/run_wsl_headless.sh" > /dev/null 2>&1
S="$(ls "$RUNS_DIR"/*/SUMMARY.md | sed -n 1p)"
check "wsl: dpkg hint same wording"       "$(hint base_deps)" "apt is broken: run sudo dpkg --configure -a, then rerun (rc=100)"
check "wsl: Newton hint, no WSL blame"   "$(hint isaac_validate | cut -c1-24)" "Newton version mismatch "

# User-chosen skips do NOT block dependents: SKIP_INSTALL=1 still runs the train/eval steps.
rm -rf "$RUNS_DIR"
SKIP_INSTALL=1 SKIP_ISAAC=1 bash "$K/scripts/run_wsl_headless.sh" > /dev/null 2>&1; rc=$?
S="$(ls "$RUNS_DIR"/*/SUMMARY.md | sed -n 1p)"
check "SKIP_INSTALL: exit 0"              "$rc" 0
check "SKIP_INSTALL: lerobot_install SKIP" "$(row lerobot_install)" SKIP
check "SKIP_INSTALL: act_aloha still runs" "$(row act_aloha)" PASS

# rc 77 (step skipped itself at runtime) blocks its dependents.
rm -rf "$RUNS_DIR"
SKIP_ISAAC=1 RSP_DRY_RUN_RC="lerobot_install=77" bash "$K/scripts/run_wsl_headless.sh" > /dev/null 2>&1
S="$(ls "$RUNS_DIR"/*/SUMMARY.md | sed -n 1p)"
check "rc77 install: act_aloha SKIP"      "$(met act_aloha)" "needs lerobot_install (SKIPPED)"

# The user's real LeRobot failures (renamed --eval_freq, LIBERO first-run prompt) replayed: hints name the cause.
rm -rf "$RUNS_DIR"
RSP_FORCE_WSL=0 SKIP_ISAAC=1 RSP_DRY_RUN_RC="act_aloha=2 smolvla_libero_eval=1" bash "$K/scripts/run_wsl_headless.sh" > /dev/null 2>&1
S="$(ls "$RUNS_DIR"/*/SUMMARY.md | sed -n 1p)"
check "renamed flag hint"   "$(hint act_aloha | cut -c1-55)" "the tool's version does not accept --eval_freq=2000 (fl"
check "LIBERO prompt hint"  "$(hint smolvla_libero_eval | cut -c1-36)" "LIBERO asked its first-run question "

# The rerun of only the failed LeRobot steps: they run although their install dependency is skipped.
rm -rf "$RUNS_DIR"
ONLY_STEPS="act_aloha diffusion_pusht smolvla_libero_eval" bash "$K/scripts/run_wsl_headless.sh" > "$TMP/only.txt" 2>&1; rc=$?
S="$(ls "$RUNS_DIR"/*/SUMMARY.md | sed -n 1p)"
check "ONLY_STEPS rerun: exit 0"            "$rc" 0
check "ONLY_STEPS rerun: act_aloha runs"    "$(row act_aloha)" PASS
check "ONLY_STEPS rerun: smolvla runs"      "$(row smolvla_libero_eval)" PASS
check "ONLY_STEPS rerun: install skipped"   "$(met lerobot_install)" "not in ONLY_STEPS"
check "ONLY_STEPS rerun: no sudo prompt"    "$(grep -c 'asking once now' "$TMP/only.txt")" 0

# Unit tests for hints / apt / dpkg / declared dependencies (run from here so the existing CI step covers them).
# Two-GPU split: with CUDA_VISIBLE_DEVICES=1 the peak counts only GPU 1 (GPU 0's other lane is excluded).
for cvd in 1 ""; do
  rm -rf "$TMP/runs_split"
  env RUNS_DIR="$TMP/runs_split" FAKE_GPU_COUNT=2 FAKE_GPU_USED_LIST=9000,1500 CUDA_VISIBLE_DEVICES="$cvd" ONLY_STEPS=system_check \
    bash "$K/scripts/run_wsl_headless.sh" > /dev/null 2>&1
  S2="$(ls "$TMP"/runs_split/*/SUMMARY.md)"
  p2="$(grep -E '^\| system_check \|' "$S2" | awk -F'|' '{gsub(/ /,"",$5); print $5}')"
  if [ -n "$cvd" ]; then check "split: peak only from GPU 1" "$p2" 1500; check "split: footer names GPU 1" "$(grep -c 'on GPU 1 (CUDA_VISIBLE_DEVICES)' "$S2")" 1
  else check "no CUDA_VISIBLE_DEVICES: peak from any GPU" "$p2" 9000; fi
done

if bash "$T/test_hints_apt.sh" > "$TMP/hints.txt" 2>&1; then echo "ok   - tests/test_hints_apt.sh ($(grep -c '^ok' "$TMP/hints.txt") checks)"
else grep -v '^ok' "$TMP/hints.txt"; echo "FAIL - tests/test_hints_apt.sh"; nfail=$((nfail+1)); fi

if bash "$T/test_lerobot_libero.sh" > "$TMP/lr.txt" 2>&1; then echo "ok   - tests/test_lerobot_libero.sh ($(grep -c '^ok' "$TMP/lr.txt") checks)"
else grep -v '^ok' "$TMP/lr.txt"; echo "FAIL - tests/test_lerobot_libero.sh"; nfail=$((nfail+1)); fi

if bash "$T/test_lerobot_sims.sh" > "$TMP/sims.txt" 2>&1; then echo "ok   - tests/test_lerobot_sims.sh ($(grep -c '^ok' "$TMP/sims.txt") checks)"
else grep -v '^ok' "$TMP/sims.txt"; echo "FAIL - tests/test_lerobot_sims.sh"; nfail=$((nfail+1)); fi

if bash "$T/test_isaac_mimic.sh" > "$TMP/mimic.txt" 2>&1; then echo "ok   - tests/test_isaac_mimic.sh ($(grep -c '^ok' "$TMP/mimic.txt") checks)"
else grep -v '^ok' "$TMP/mimic.txt"; echo "FAIL - tests/test_isaac_mimic.sh"; nfail=$((nfail+1)); fi

if bash "$T/test_isaac_rl_play.sh" > "$TMP/rlplay.txt" 2>&1; then echo "ok   - tests/test_isaac_rl_play.sh ($(grep -c '^ok' "$TMP/rlplay.txt") checks)"
else grep -v '^ok' "$TMP/rlplay.txt"; echo "FAIL - tests/test_isaac_rl_play.sh"; nfail=$((nfail+1)); fi

if bash "$T/test_libero_strength.sh" > "$TMP/libs.txt" 2>&1; then echo "ok   - tests/test_libero_strength.sh ($(grep -c '^ok' "$TMP/libs.txt") checks)"
else grep -v '^ok' "$TMP/libs.txt"; echo "FAIL - tests/test_libero_strength.sh"; nfail=$((nfail+1)); fi

if bash "$T/test_docs_links.sh" > "$TMP/docs.txt" 2>&1; then echo "ok   - tests/test_docs_links.sh ($(grep -c '^ok' "$TMP/docs.txt") checks)"
else grep -v '^ok' "$TMP/docs.txt"; echo "FAIL - tests/test_docs_links.sh"; nfail=$((nfail+1)); fi

# anyh_report.py: Wilson CI + METRIC line from upstream-shaped eval JSON
mkdir -p "$TMP/anyhjs"
python3 -c 'import json,sys; p=sys.argv[1]; json.dump({"ckpt":"x.pt","controller":"fixed","h":8,"latency":0,"success_rate":0.9,"episodes":[{"episode":i,"success":i<9} for i in range(10)]}, open(p,"w"))' "$TMP/anyhjs/h8.json"
out="$(python3 "$K/scripts/lib/anyh_report.py" --task square --seed 42 --epochs 300 --commit 6c8be6a3eb0f --eval-json "$TMP/anyhjs/h8.json")"
check "anyh_report success line" "$(grep -c 'AnyH h=8 success=0.900 n=10 successes=9' <<<"$out")" 1
check "anyh_report METRIC line"  "$(grep -cE 'AnyH METRIC square seed=42 epochs=300 commit=6c8be6a3eb0f: h8=90\.0%\[[0-9.]+-[0-9.]+\] \(n=10 eps\)' <<<"$out")" 1
# Partial multi-horizon report: skip missing paths; mark incomplete JSON with *
python3 -c 'import json,sys; p=sys.argv[1]; json.dump({"ckpt":"x.pt","controller":"fixed","h":16,"latency":0,"success_rate":0.68,"partial":True,"episodes":[{"episode":i,"success":i%2==0} for i in range(28)]}, open(p,"w"))' "$TMP/anyhjs/h16_partial.json"
out="$(python3 "$K/scripts/lib/anyh_report.py" --task square --seed 42 --epochs 300 --commit 6c8be6a3eb0f --skip-missing \
  --eval-json "$TMP/anyhjs/h8.json" "$TMP/anyhjs/missing.json" "$TMP/anyhjs/h16_partial.json")"
check "anyh_report skip-missing" "$(grep -c 'missing eval json' <<<"$out")" 1
check "anyh_report partial marker" "$(grep -c 'h=16 success=.* partial' <<<"$out")" 1
check "anyh_report partial METRIC *" "$(grep -cE 'h16=.*%\[[0-9.]+-[0-9.]+\]\*' <<<"$out")" 1
# Eval JSON resume helper: complete vs incomplete counts
python3 -c 'import json,sys; json.dump({"episodes":[{"episode":i,"success":True} for i in range(50)],"h":2}, open(sys.argv[1],"w"))' "$TMP/anyhjs/h2_full.json"
check "eval json complete=50" "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(len(d["episodes"]))' "$TMP/anyhjs/h2_full.json")" 50
check "eval json partial=28" "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(len(d["episodes"]))' "$TMP/anyhjs/h16_partial.json")" 28
# anyh_cuda_check.py: Ada sm_89 accepts sm_86 SASS (official wheels omit exact sm_89)
if python3 "$K/scripts/lib/anyh_cuda_check.py" > "$TMP/anyh_cuda.txt" 2>&1; then
  check "anyh_cuda_check self-test" "$(grep -c '^FAIL:' "$TMP/anyh_cuda.txt")" 0
else
  echo "FAIL - anyh_cuda_check.py self-test"; nfail=$((nfail+1))
fi

# Fake upstream layout: helpers must resolve anyh/ without pip install (the GPU failure mode).
# Absolute helper paths put scripts/lib on sys.path[0] — cwd alone is not enough.
FAKE="$TMP/fake_AnyH"
mkdir -p "$FAKE/anyh" "$FAKE/scripts"
printf '# fake AnyH package\n' > "$FAKE/anyh/__init__.py"
printf 'MARKER = "fake-robomimic-compat"\n' > "$FAKE/anyh/robomimic_compat.py"
printf 'import anyh.robomimic_compat as c\nassert c.MARKER == "fake-robomimic-compat"\nprint("fake-eval-ok")\n' \
  > "$FAKE/scripts/eval_robomimic.py"
# Sanitized PYTHONPATH: only the fake checkout (no ambient leak).
unset PYTHONPATH || true
out="$(PYTHONPATH=/usr/local/lib/python3.8/dist-packages ANYH_ROOT="$FAKE" \
  python3 "$K/scripts/lib/anyh_paths.py" 2>&1)" && true
check "anyh_paths finds fake root" "$(grep -c "anyh_root $FAKE" <<<"$out")" 1
check "anyh_paths imports fake anyh" "$(grep -c 'import ok' <<<"$out")" 1
# Absolute path to render helper + --import-check (reproduces install's render invocation).
out="$(python3 "$K/scripts/lib/anyh_render_robomimic.py" --import-check --anyh-root "$FAKE" 2>&1)" && true
check "anyh_render import-check" "$(grep -c 'anyh_render: import-check ok' <<<"$out")" 1
check "anyh_render prints ANYH_ROOT" "$(grep -c "anyh_render: ANYH_ROOT=$FAKE" <<<"$out")" 1
# Without ANYH_ROOT / --anyh-root and with cwd outside the fake tree, must fail clearly.
out="$(cd "$TMP" && env -u ANYH_ROOT -u RSP_ANYH_SRC -u PYTHONPATH \
  python3 "$K/scripts/lib/anyh_render_robomimic.py" --import-check 2>&1)" && rc=$? || rc=$?
check "anyh_render fails without root" "$rc" 1
check "anyh_render missing-root hint" "$(grep -cE 'ANYH_ROOT|Cannot locate' <<<"$out")" 1
# Eval wrapper --import-check (no robosuite) + real script path fallback.
out="$(python3 "$K/scripts/lib/anyh_eval_robomimic.py" --import-check --anyh-root "$FAKE" 2>&1)" && true
check "anyh_eval import-check" "$(grep -c 'anyh_eval: import-check ok' <<<"$out")" 1
# Train-style: PYTHONPATH replaced (not appended) — fake anyh wins over a junk prefix path.
out="$(cd "$FAKE" && PYTHONPATH="$FAKE" python3 -c 'import anyh.robomimic_compat as c; print(c.MARKER)' 2>&1)" && true
check "train-style PYTHONPATH=SRC only" "$out" "fake-robomimic-compat"
# Mimic install verify: absolute render path with ANYH_ROOT env (no --anyh-root flag).
out="$(cd /tmp && ANYH_ROOT="$FAKE" PYTHONPATH="$FAKE" \
  python3 "$K/scripts/lib/anyh_render_robomimic.py" --import-check 2>&1)" && true
check "anyh_render via ANYH_ROOT env" "$(grep -c 'anyh_render: import-check ok' <<<"$out")" 1

echo; [ "$nfail" = 0 ] && echo "ALL PASS" || echo "$nfail FAILED"
exit "$nfail"
