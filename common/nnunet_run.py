# ============================================================================
# common/nnunet_run.py
#
# Purpose:
#   Thin, config-driven wrappers around the nnU-Net v2 CLI for planning,
#   preprocessing and training. Centralizes:
#     * setting the three nnU-Net env vars from config,
#     * registering our external trainers via nnUNet_extTrainer (the task dirs),
#     * the ResEnc planner selection (M/L/XL) from config,
#     * choosing the nnU-Net configuration (3d_fullres / 2d) per dataset dim.
#
# Inputs:   Config + dataset name/id.
# Outputs:  runs nnU-Net subprocesses; returns the dataset id / config used.
# Pipeline: used by task1_cine/train.py and task2_lge/train.py.
# ============================================================================
from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import List, Optional

from .config import Config, export_nnunet_env


def dataset_id(dataset: str) -> str:
    """'Dataset011_CINE_SAX' -> '11'."""
    m = re.match(r"Dataset(\d+)", dataset)
    if not m:
        raise ValueError(f"bad dataset name: {dataset}")
    return str(int(m.group(1)))


def nnunet_config_for(cfg: Config, dataset: str) -> str:
    """Map a dataset's dim to the nnU-Net configuration name."""
    return "3d_fullres" if cfg.datasets[dataset]["dim"] == "3d" else "2d"


def planner_name(cfg: Config) -> str:
    return str(cfg.get("planner", "preset", default="nnUNetPlannerResEncUNetL"))


def setup_env(cfg: Config, gpu: Optional[int] = None) -> dict:
    """Set nnU-Net env vars + nnUNet_extTrainer (our trainer task dirs).

    gpu: CUDA device index to pin via CUDA_VISIBLE_DEVICES. An explicit value wins;
    otherwise falls back to config.yaml's compute.gpu_id, but ONLY if the caller
    hasn't already set CUDA_VISIBLE_DEVICES in the environment (so `CUDA_VISIBLE_DEVICES=1
    python ...` and an organizer-assigned device inside the container are respected).
    If neither is set, leaves the caller's environment untouched.
    """
    env = export_nnunet_env(cfg)
    task_dirs = [str(cfg.repo_root / "task1_cine"), str(cfg.repo_root / "task2_lge")]
    os.environ["nnUNet_extTrainer"] = os.pathsep.join(task_dirs)
    env["nnUNet_extTrainer"] = os.environ["nnUNet_extTrainer"]

    gpu_id = gpu if gpu is not None else cfg.get("compute", "gpu_id", default=None)
    if gpu is None and "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]   # respect caller's pin
    elif gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Reduce CUDA fragmentation on the shared 4090 (recommended by the OOM
    # message itself). Harmless for CPU-only planning. Don't clobber a value
    # the caller already set.
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTORCH_CUDA_ALLOC_CONF"] = os.environ["PYTORCH_CUDA_ALLOC_CONF"]
    return env


def _run(cmd: List[str], extra_env: Optional[dict] = None) -> None:
    e = os.environ.copy()
    if extra_env:
        e.update(extra_env)
    # Ensure the venv's console scripts (nnUNetv2_*) are on PATH for the subprocess.
    venv_bin = os.path.dirname(sys.executable)
    e["PATH"] = venv_bin + os.pathsep + e.get("PATH", "")
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=e)


def plan_and_preprocess(cfg: Config, dataset: str, configurations: Optional[List[str]] = None,
                        np_procs: int = 4, verify_integrity: bool = True,
                        no_pp: bool = False) -> None:
    """
    Run ResEnc planning + preprocessing for a dataset.
    Equivalent to:
      nnUNetv2_plan_and_preprocess -d <ID> -pl <ResEncPlanner> -c <configs> ...

    If planner.gpu_memory_target_gb is set in config, it is passed through as
    -gpu_memory_target so patch/batch sizes fit a reduced (shared-GPU) budget.
    no_pp=True skips preprocessing (re-plan only) — safe when only the memory
    target changed, since the preprocessed data identifier is unaffected.
    """
    setup_env(cfg)
    did = dataset_id(dataset)
    cfgs = configurations or [nnunet_config_for(cfg, dataset)]
    cmd = ["nnUNetv2_plan_and_preprocess", "-d", did, "-pl", planner_name(cfg),
           "-c", *cfgs, "-np", str(np_procs)]
    mem = cfg.get("planner", "gpu_memory_target_gb", default=None)
    if mem is not None:
        cmd += ["-gpu_memory_target", str(mem)]
    if no_pp:
        cmd.append("--no_pp")
    if verify_integrity:
        cmd.append("--verify_dataset_integrity")
    _run(cmd)


def train(cfg: Config, dataset: str, fold: int = 0, trainer: str = "nnUNetTrainerCMR",
          configuration: Optional[str] = None, device: str = "cuda",
          plans_identifier: Optional[str] = None, extra: Optional[List[str]] = None,
          gpu: Optional[int] = None) -> None:
    """
    Train one fold with our trainer.
      nnUNetv2_train <ID> <config> <fold> -tr <trainer> -p <ResEncPlans> -device <dev>
    The ResEnc plans identifier defaults to the planner's plans name.
    gpu pins the physical CUDA device (see setup_env); irrelevant for device="cpu".
    """
    setup_env(cfg, gpu=gpu)
    did = dataset_id(dataset)
    conf = configuration or nnunet_config_for(cfg, dataset)
    # ResEnc plans are written as e.g. "nnUNetResEncUNetLPlans".
    plans = plans_identifier or _resenc_plans_name(planner_name(cfg))
    cmd = ["nnUNetv2_train", did, conf, str(fold), "-tr", trainer,
           "-p", plans, "-device", device]
    if extra:
        cmd += extra
    _run(cmd)


def _resenc_plans_name(planner: str) -> str:
    """nnUNetPlannerResEncL -> nnUNetResEncUNetLPlans (nnU-Net 2.8 plans id)."""
    size = planner.replace("nnUNetPlannerResEnc", "")  # 'M' | 'L' | 'XL'
    if size in ("M", "L", "XL"):
        return f"nnUNetResEncUNet{size}Plans"
    # Fallback: non-ResEnc / custom planner -> derive a *Plans name.
    return planner.replace("Planner", "Plans")
