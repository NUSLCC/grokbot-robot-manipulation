# Sources (all fetched 2026-10-29; AnyH 2026-12-07)

| Topic | Source |
|---|---|
| AnyH paper, project page, official code, Square config / train / eval | arXiv [2612.04360](https://arxiv.org/abs/2612.04360); https://enderfga.cn/AnyH; https://github.com/Enderfga/AnyH (`6c8be6a3eb0fbab7e5ce68a844ef231d0f6cdb4a`: README.md, requirements.txt, configs/square.yaml, scripts/{train,eval_robomimic,render_robomimic,convert_robomimic}.py, docs/training.md). Table 2 numbers from the arXiv abstract/HTML (§4.2). |
| openpi install, VRAM table, LoRA configs, PyTorch notes, troubleshooting | https://github.com/Physical-Intelligence/openpi (README.md, pyproject.toml, src/openpi/training/config.py, scripts/serve_policy.py, docs/docker.md) |
| openpi LIBERO eval + results | https://github.com/Physical-Intelligence/openpi/tree/main/examples/libero |
| OpenVLA-OFT requirements, setup, LIBERO eval/fine-tune VRAM | https://github.com/moojink/openvla-oft (README.md, SETUP.md, LIBERO.md, pyproject.toml) |
| LeRobot install, extras, CUDA variants | https://github.com/huggingface/lerobot (README.md, pyproject.toml, docs/source/installation.mdx); PyPI `lerobot` 0.6.1 |
| LeRobot VRAM per policy group | docs/source/hardware_guide.mdx |
| LeRobot LIBERO, SmolVLA, pi0, pi0.5, GR00T, rename map, Arena | docs/source/{libero,smolvla,pi0,pi05,groot,rename_map,envhub_isaaclab_arena}.mdx |
| SmolVLA LIBERO checkpoint config | https://huggingface.co/lerobot/smolvla_libero (config.json) |
| GR00T N1.7 requirements, install, checkpoints, LIBERO | https://github.com/NVIDIA/Isaac-GR00T (README.md, getting_started/hardware_recommendation.md, examples/LIBERO/README.md) |
| LIBERO | https://github.com/Lifelong-Robot-Learning/LIBERO |
| SimplerEnv | https://github.com/simpler-env/SimplerEnv |
| ManiSkill3 install, PPO / DP baselines | https://github.com/haosulab/ManiSkill ; https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html ; PyPI mani-skill 3.0.1 |
| RoboTwin 2.0 | https://github.com/RoboTwin-Platform/RoboTwin ; https://robotwin-platform.github.io/doc/usage/robotwin-install.html |
| SimpleVLA-RL | https://github.com/PRIME-RL/SimpleVLA-RL (README.md, SETUP.md) |
| RLinf | https://github.com/RLinf/RLinf (README.md, docs/source-en/rst_source/start/{installation,vla}.rst) |
| Isaac Lab 3.0.0 | https://github.com/isaac-sim/IsaacLab (README.md; release/3.0.0: VERSION, pyproject.toml, isaaclab.sh, source/isaaclab/isaaclab/cli/__init__.py, task `__init__.py` files, docs/source/isaaclab/installation.rst, docs/source/how-to/run_rl_training.rst, docs/source/features/imitation-learning/teleop_imitation.rst, docs/source/experimental-features/rlinf_vla_posttraining.rst) |
| Isaac Sim 6.2 requirements | https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html |
| Isaac Lab-Arena | https://github.com/isaac-sim/IsaacLab-Arena (README.md) |
| Tags used for pins | `git ls-remote --tags`: lerobot v0.6.1, Isaac-GR00T n1.7-release, ManiSkill v3.0.1, RLinf v0.4 |
