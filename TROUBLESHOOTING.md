Troubleshooting

This page lists common issues and fixes observed while hardening the kit. See also [docs/ISAAC_LAB.md](docs/ISAAC_LAB.md) and [docs/SETUP.md](docs/SETUP.md).

- Driver and CUDA toolkits
  - Symptom: Torch/OFT/GR00T wheels mismatch CUDA; flash-attn build fails; CuRobo/pytorch3d builds fail.
  - Fix: Do not change the NVIDIA driver. When a CUDA toolkit is required for building, install a side-by-side CUDA 12 toolkit only (never the driver): INSTALL_CUDA_TOOLKIT=12-4 bash scripts/01_base_deps.sh. For that script only, set CUDA_HOME=/usr/local/cuda-12.4.
- Ubuntu 22.04 vs 24.04
  - Both are supported. 01_base_deps.sh picks apt names per release (24.04: libgl1 + libglx-mesa0 instead of libgl1-mesa-glx) and skips any name apt does not know. System Python on 24.04 is 3.12 and PEP 668 "externally managed": the kit never pip-installs into it, and every framework gets its own Python via uv or conda (3.8 / 3.10 / 3.11 / 3.12).
- apt is broken: "E: dpkg was interrupted, you must manually run 'sudo dpkg --configure -a'" (base_deps rc=100)
  - Cause: an earlier apt/dpkg run (any package, not this kit) was interrupted, so apt refuses every install.
  - Fix: 01_base_deps.sh now detects this and runs `sudo dpkg --configure -a` once (logged) before installing; set RSP_AUTO_DPKG_CONFIGURE=0 to only report it. If that command fails, read its error, fix that package, and rerun.
- apt update warnings from third-party sources (e.g. NO_PUBKEY for a vendor repo)
  - These are printed as one "note: apt source could not be refreshed and was ignored" line per source and never fail the install: every package the kit needs comes from Ubuntu's own archive. Fix the vendor's key separately if you need that repo's updates.
- Dependent steps in run_wsl_headless.sh
  - A step whose dependency FAILED, or was SKIPPED because it could not run, is SKIP ("needs X (FAILED)" / "needs X (SKIPPED)"). A dependency skipped on purpose (SKIP_INSTALL=1, SKIP_STEPS, ONLY_STEPS) is assumed already installed, so its dependents still run.
- Isaac Lab 3.0 smoke fails: AttributeError: 'ModelBuilder' object has no attribute '_cloth_label'
  - Cause: Newton version mismatch. The Isaac Lab env has a newer newton (seen: 1.8.0.dev0) than Isaac Lab v3.0.0 pins in its pyproject.toml: newton[sim]==1.6.1, warp-lang==1.17.0, mujoco~=3.12.0, mujoco-warp~=3.12.0, newton-usd-schemas>=0.5.0. Isaac Lab 3.0's 'default' physics is Newton, so every default smoke/RL run fails.
  - Check: 02_isaaclab_validate.sh prints a 'Newton/Warp pins' row (detect-only; the kit never changes the Isaac env).
  - Fix (run it yourself; it changes the Isaac env): `uv pip install --python <ISAAC_PY> "newton[sim]==1.6.1" "mujoco~=3.12.0" "mujoco-warp~=3.12.0" "warp-lang==1.17.0" "newton-usd-schemas>=0.5.0"` (ISAAC_PY is shown by 00_check_system.sh, e.g. ~/IsaacLab/.venv/bin/python). Then rerun `ONLY_STEPS="isaac_validate isaac_physx_smoke isaac_rl_franka" SKIP_INSTALL=1 bash scripts/run_wsl_headless.sh`.
- PYTHONPATH/LD_LIBRARY_PATH leaks from Isaac scripts
  - Symptom: Other envs break after using Isaac; import conflicts, missing GL libs.
  - Fix: Ensure your shell does not source setup_conda_env.sh or setup_python_env.sh automatically. The kit strips these via clean_python_env(). Open a fresh shell.
- Headless EGL (MuJoCo) errors
  - Symptom: EGL/GLFW errors; LIBERO fails to render.
  - Fix: MUJOCO_GL=egl (default). Check ldconfig -p | grep EGL_nvidia. As a fallback, use MUJOCO_GL=osmesa (CPU) or MUJOCO_GL=glx with a display/xvfb.
- SAPIEN/Vulkan errors (ManiSkill3, SimplerEnv, RoboTwin)
  - Symptom: vk::... ErrorExtensionNotPresent or segfault on first make().
  - Fix: Install libvulkan1 and verify /usr/share/vulkan/icd.d/nvidia_icd.json exists (00_check_system.sh checks). In Docker, add -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics. For CI/cpu-only smoke, the kit only imports modules without launching a renderer.
- Gated Hugging Face models
  - Symptom: 401/403 pulling nvidia/Cosmos-Reason2-2B (GR00T) or google/paligemma-3b-pt-224 (pi0/pi0.5 tokens).
  - Fix: ~/robot-sim/envs/lerobot/bin/hf auth login and accept the gated repos. The README links the exact IDs.
- Isaac Sim 6.2 headless first-launch slowness
  - Symptom: 02_isaaclab_validate.sh headless isaacsim_physx run is slow or times out.
  - Fix: First launch compiles and caches shaders. Re-run; check that the isaacsim wheel or binary is visible in the env.
- FFmpeg vs torchcodec (GR00T)
  - Symptom: torchcodec “We support versions 4, 5, 6 and 7”.
  - Fix: Ubuntu 22.04 apt ffmpeg 4.4 is OK. Ubuntu 24.04 ships 6.x; the kit warns but continues.
- Disk space
  - Symptom: Downloads fail or the machine fills up.
  - Fix: Set RSP_HOME to a large disk; consider setting HF_HOME as well. DATA: OFT RLDS LIBERO ≈ 10 GB; lerobot/libero 1.9 GB vs HuggingFaceVLA/libero 69.9 GB.

- openpi `uv sync` conflicts
  - Symptom: `uv sync` fails with a resolver conflict in the openpi env.
  - Fix: `rm -rf .venv && uv sync`; `uv self update` (openpi README).
- JAX OOM during openpi LoRA fine-tuning
  - Symptom: JAX runs out of memory on a 24 GB card.
  - Fix: `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` (default in the script); close other GPU processes (`nvidia-smi`); disable EMA.
- openpi CUDA errors
  - Symptom: CUDA library conflicts at runtime.
  - Fix: openpi says system CUDA libs can conflict, since the wheels already bring CUDA; try removing system CUDA from `LD_LIBRARY_PATH`.
- GR00T: `CUDA_HOME is unset`
  - Fix: `export CUDA_HOME=/usr/local/cuda` (or run its `scripts/deployment/dgpu/install_deps.sh`).
- π0/π0.5: `QUANTILES normalization mode requires q01 and q99`
  - Fix: use MEAN_STD mapping (already in the script) or `lerobot-edit-dataset … recompute_stats`.
- LeRobot feature-key mismatch on SmolVLA / LIBERO
  - Fix: `--rename_map` (the eval scripts set `image→camera1`, `image2→camera2`).
- OpenVLA-OFT results far below the paper
  - Fix: `--center_crop True`; evaluate on the same GPU type you trained on, or merge LoRA on the eval GPU (LIBERO.md).
- Isaac Lab smoke test fails only with `physics=isaacsim_physx`
  - Symptom: Newton smokes pass, the PhysX / Isaac Sim smoke fails.
  - Fix: the Isaac Sim wheel or binary is not visible in the env; check `02_…/report.txt`. The first launch caches shaders and can be slow.

WSL2 (Windows 11, Ubuntu 24.04) - see docs/WSL2.md

- WSL2: nvidia-smi fails or libcuda is missing
  - Symptom: 00_check_system.sh FAILs on nvidia-smi or /usr/lib/wsl/lib.
  - Fix: Install or update the NVIDIA driver on WINDOWS only, run `wsl --update` and `wsl --shutdown` in PowerShell, then reopen Ubuntu. /usr/lib/wsl/lib must contain libcuda.so*. Never install nvidia-driver-*, cuda-drivers or the `cuda` metapackage inside WSL; if you did, `sudo apt-get remove --purge` them and run `wsl --shutdown`.
- WSL2: Vulkan / SAPIEN (ManiSkill, SimplerEnv, RoboTwin)
  - Symptom: `vk::...ErrorExtensionNotPresent`, `ErrorIncompatibleDriver`, or "failed to find a rendering device"; `vulkaninfo --summary` shows only llvmpipe.
  - Why: WSL2 exposes CUDA (libcuda/libnvidia-ml under /usr/lib/wsl/lib) but no NVIDIA Vulkan ICD, and Ubuntu 24.04's Mesa ships no D3D12 Vulkan driver.
  - Fix: train/maniskill_ppo.sh uses MS_RENDER=auto. It falls back to state-only PPO with render_backend="none" (GPU PhysX still runs on CUDA; no eval videos). RGB PPO, SimplerEnv and RoboTwin evals need a native Linux machine.
- WSL2: MuJoCo EGL / OSMesa slowness
  - Symptom: LIBERO/ALOHA evals say "Using MUJOCO_GL=osmesa" and take much longer.
  - Why: WSL2 has no NVIDIA EGL. OSMesa (or Mesa llvmpipe EGL) renders on the CPU.
  - Fix: Expected. Keep N_EPISODES/TRIALS small (QUICK=1), and give WSL more processors in .wslconfig. Force a backend with MUJOCO_GL=osmesa|egl. RSP_WSL_RENDER_FALLBACK=0 disables the fallback.
- WSL2: Isaac Sim shader cache / first launch
  - Symptom: The first isaac_* step is very slow or hits SMOKE_TIMEOUT.
  - Fix: First launch compiles shaders into the cache on the Linux side (~/.cache/ov, ~/.nv). Rerun it. Isaac Sim on WSL2 is not officially supported by NVIDIA; Newton-physics RL is the most likely to work, Kit/PhysX may fail (ISAAC_PHYSX=0 skips it).
- WSL2: processes killed / rc=137 / "Killed"
  - Fix: Raise memory and swap in %UserProfile%\.wslconfig (example in docs/WSL2.md), run `wsl --shutdown`, reopen Ubuntu. On a laptop keep memory at most ~75% of physical RAM.
- WSL2: everything is very slow under /mnt/c
  - Fix: Clone into the Linux home (`cd ~`), not /mnt/c. 00_check_system.sh warns about the repo and FAILs if RSP_HOME is under /mnt. Open results from Windows via \\wsl$\Ubuntu-24.04\home\<user>\...
- Blackwell (RTX 5090): "no kernel image is available for execution on the device"
  - Why: That env's torch has no sm_120 kernels (needs torch >= 2.7 built for CUDA >= 12.8). Affects OpenVLA-OFT (torch 2.2) and SimpleVLA-RL (torch 2.4).
  - Fix: Use cu128 envs (LeRobot, ManiSkill, GR00T, Isaac Lab are fine). Experimental: OFT_TORCH_OVERRIDE=1 bash scripts/12_install_openvla_oft.sh; OPENPI_TORCH_CU128=1 bash scripts/11_install_openpi.sh. flash-attn on Blackwell needs a CUDA >= 12.8 toolkit (INSTALL_CUDA_TOOLKIT=12-8 bash scripts/01_base_deps.sh); otherwise it is skipped.
- Laptop GPU slower than expected
  - Fix: Plug in the charger, set Windows power mode to "Best performance", and keep the laptop cool. Sustained clocks on a laptop GPU are lower than on a desktop card.
- Isaac Lab 3.0: "unrecognized arguments: --headless"
  - Fix: Isaac Lab 3.0 removed --headless. Use `--viz none` (the kit passes ISAACLAB_HEADLESS_FLAGS="--viz none --livestream 0").
- Isaac Lab RL play hangs forever after training (KukaAllegro / Franka with `PLAY=1`)
  - Cause: Isaac Lab 3.0 `isaaclab play` runs `while …` until Ctrl+C unless `--video` is set. Headless kit flags use `--viz none`, which is incompatible with `--video`.
  - Fix: `scripts/train/isaaclab_rl_franka.sh` bounds play with `PLAY_TIMEOUT=180` (default). Override with `PLAY_TIMEOUT=300` or `PLAY_TIMEOUT=0` (unbounded). For a clip-bounded native exit: `VIDEO=1 VIDEO_LENGTH=200` (drops `--viz none` for play only).

## LeRobot: `lerobot-train: error: unrecognized arguments: --eval_freq=...`
LeRobot renamed flags between releases: `--eval_freq` became `--env_eval_freq` in v0.6.0, and on `main` after v0.6.1
`--wandb.*` became `--trackio.*`. The train scripts now read `lerobot-train --help` and pass the spelling your
installed LeRobot accepts (`lerobot-train flags: ...` line in the step log). The kit pins `LEROBOT_REF=v0.6.1`
(scripts/lib/versions.env); `LEROBOT_REF=main` also works.

## LIBERO: `EOFError: EOF when reading a line` (libero/libero/__init__.py)
On first import LIBERO asks "Do you want to specify a custom path for the dataset folder? (Y/N)" if its
`config.yaml` is missing; headless steps have no keyboard, so `input()` fails. The kit now writes LIBERO's default
config (what answering N writes) per env, under `$RSP_HOME/config/libero/<env>/config.yaml`, and exports
`LIBERO_CONFIG_PATH` (install steps and every LIBERO eval). To use your own config, export `LIBERO_CONFIG_PATH`.
Any other `EOFError` in a step log means some tool asked an interactive question; the prompt is just above it.

## LeRobot eval: `NamespaceNotFound: Namespace gym_aloha not found` / `gym_pusht not found` after training
Training finished, then the sim eval failed while building its envs. In LeRobot v0.6.1 (and `main` as of 2026-10)
this is usually NOT a missing package: with `eval.batch_size > 1` LeRobot builds an async vector env with
multiprocessing "forkserver", and those fresh worker processes never import `gym_aloha` / `gym_pusht`, so
`gym.make` cannot find the namespace (upstream issue huggingface/lerobot#4931; the traceback goes through
`gymnasium/vector/utils/misc.py` / `_async_worker`). The kit now:
- runs LeRobot's sim evals in-process (`--eval.use_async_envs=false`; `LEROBOT_ASYNC_EVAL=1` restores LeRobot's default),
- checks before training that the sim imports, builds and renders headless (`sim probe ok: ...` line in the step log),
  and installs a missing `aloha` / `pusht` extra on the spot (`LEROBOT_AUTO_EXTRAS=0` makes it fail fast instead),
- verifies both sims in `scripts/10_install_lerobot.sh` (rerunning it only adds what is missing).

The checkpoint is saved before the eval, so a finished training does not need to be redone:
`EVAL_ONLY=1 bash scripts/train/lerobot_act_aloha.sh` (or `lerobot_diffusion_pusht.sh`) evaluates the newest
`$RSP_HOME/checkpoints/<name>_*/checkpoints/last/pretrained_model` (or `CKPT=<that dir>`). Through the runner:
`EVAL_ONLY=1 ONLY_STEPS="act_aloha diffusion_pusht" bash scripts/run_wsl_headless.sh`.

Headless rendering: ALOHA renders with MuJoCo (`MUJOCO_GL=egl`, OSMesa fallback chosen automatically on WSL2);
PushT renders with pygame (`SDL_VIDEODRIVER=dummy`, set by the runner and the script).

GPU memory of `diffusion_pusht`: the step's GPU number is the whole card's `memory.used`, and the user's 22 GB peak
came from training (the eval had not started). The model is 263M parameters (~1 GB fp32; ~4 GB with grads + Adam),
and forward+backward activations at batch 32 measured under 1 GB on CPU, so most of that peak is PyTorch's cached
memory and cuDNN autotune workspaces (LeRobot sets `cudnn.benchmark=True`), not a hard requirement: cuDNN picks
algorithms that fit the free memory. The diffusion script sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
(if unset) to keep that cache compact. If a shared 24 GB card still runs out: `BATCH=16`, or add
`--cudnn_deterministic=true` by hand (slower).

## Isaac Lab Mimic: `EOFError` after "model directory ... already exists! overwrite? (y/n)"

robomimic asks this with `input()` when the experiment folder from an earlier run exists; headless runs cannot
answer. Fixed: each run trains into its own folder (`bc_rnn_low_dim_franka_stack-<timestamp>`), and an existing
`MIMIC_EXP_NAME` folder is moved to `<dir>.bak-<timestamp>` (never deleted). `git pull`, then rerun only Mimic:

```bash
RUN_MIMIC=1 SKIP_INSTALL=1 ONLY_STEPS=isaac_mimic bash scripts/run_wsl_headless.sh
```

The rerun reuses `generated_dataset.hdf5` when it holds at least `N_GEN` demos (`REUSE_DATA=0` regenerates).

## Isaac Lab Mimic: `[FAIL] No robomimic checkpoint found` after training finished
Annotate, generate and train all finished (`finished run successfully!`, `save checkpoint to .../model_epoch_N.pth`),
then the play stage could not find the model. robomimic (Isaac Lab release/3.0.0) saves to
`$ISAACLAB_PATH/logs/robomimic/<task>/<experiment>/<timestamp>/models/model_epoch_N.pth`, one folder deeper than
the old lookup searched. The kit now takes the newest `*/models/*.pth` at any depth under
`logs/robomimic/IsaacContrib-Stack-Cube-Franka-IK-Rel` (then anywhere under `logs/robomimic`), and prints
`[ OK ] robomimic checkpoint: <path>` before playing. `CHECKPOINT=/path/model_epoch_N.pth` overrides it.

The dataset and the checkpoint are kept, so rerun only the play stage (no download, annotate, generate or training):
```bash
RUN_MIMIC=1 QUICK=1 MIMIC_STAGE=play ONLY_STEPS=isaac_mimic bash scripts/run_wsl_headless.sh
# or directly: STAGE=play N_ROLLOUTS=5 bash scripts/train/isaaclab_mimic_stack.sh
```
`MIMIC_STAGE` (or `STAGE`) = `all|annotate|generate|train|play`. `QUICK=1` plays 5 rollouts, otherwise 50.
The step's metric is play.py's result (`Successful trials: K, out of N trials` / `Success rate: x`), e.g.
`play success 40.0% (2/5 rollouts)`. A QUICK model (20 demos, 20 epochs) is not expected to stack well.

The `OpenGL/EGL problem` hint that this failure printed was wrong: Isaac Sim's headless start-up warnings
(`[Warning] [omni.platforminfo.plugin] failed to open the default display. Can't verify X Server version.`) and
robomimic's `egl-probe` dependency are normal on a machine without a display, and the hints now ignore them.

## openpi π0.5 LIBERO: 0% success, `Nan, Inf or huge value in CTRL`, or a success rate far below the published one

The policy is getting NaN or wrong weights. Check the checkpoint and host first (CPU only, about 5-10 min):

```bash
DIAG_ONLY=ckpt bash scripts/diag/openpi_policy_check.sh 2>&1 | grep -E '^(FILES|PARAMS)_|differ|VERDICT'
```

- `FILES_GCS_MISMATCH` > 0: the download differs from gs://openpi-assets. Move the cache folder aside and let openpi download it again.
- `FILES_READS_MATCH=0` or `PARAMS_READS_MATCH=0`: the same files read twice give different data. This is the host (RAM, disk), not the GPU: run memtest86+, look for MCE/EDAC lines (`sudo dmesg | grep -iE 'mce|edac'`), and set the RAM back to stock speed (no XMP).

Then the GPUs: `DIAG_GPUS="0 1" bash scripts/diag/openpi_policy_check.sh` (VRAM, matmul, restore, inference per card). For one card's health: `nvidia-smi -q -i 1 -d ECC,TEMPERATURE,PERFORMANCE,CLOCK` and `sudo dmesg | grep -i xid`.
