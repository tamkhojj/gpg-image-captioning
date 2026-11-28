"""Environment & Configuration Diagnostic Tool for GPG-SGCD."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpg_sgcd.config.loader import load_config


def main() -> None:
    print("=" * 72)
    print("GPG-SGCD Environment & Dataset Verification")
    print("=" * 72)

    try:
        import torch
        print(f"[OK] PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"     GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("[FAIL] PyTorch is not installed.")

    for pkg in ["transformers", "networkx", "matplotlib", "seaborn", "pycocoevalcap", "yaml"]:
        try:
            __import__(pkg)
            print(f"[OK] Package '{pkg}' found.")
        except ImportError:
            print(f"[WARN] Package '{pkg}' is missing.")

    cfg = load_config("configs/default.yaml")
    print("\n--- Checking Grounding DINO Assets ---")
    for label, path_str in [
        ("GroundingDINO Repo", cfg.model.grounding_dino.repo_path),
        ("GroundingDINO Config", cfg.model.grounding_dino.config_path),
        ("GroundingDINO Weights", cfg.model.grounding_dino.checkpoint_path),
    ]:
        status = "OK" if Path(path_str).exists() else "MISSING"
        print(f"[{status}] {label}: {path_str}")

    print("\n--- Checking Dataset Paths (User-Supplied) ---")
    for _, ds_cfg in cfg.datasets.items():
        if not ds_cfg.images_dir or not ds_cfg.captions_path:
            print(
                f"[EMPTY] {ds_cfg.name}: Path not set. Download dataset and fill "
                f"configs/datasets.yaml or env vars ({ds_cfg.env_images_var}, {ds_cfg.env_captions_var})."
            )
        else:
            ok = Path(ds_cfg.images_dir).exists() and Path(ds_cfg.captions_path).exists()
            print(f"[{'OK' if ok else 'NOT FOUND'}] {ds_cfg.name}: {ds_cfg.images_dir} | {ds_cfg.captions_path}")


if __name__ == "__main__":
    main()
