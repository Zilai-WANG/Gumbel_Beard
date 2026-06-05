import argparse
import os
from pathlib import Path

import torch


def _strip_prefix_if_present(state_dict, prefix):
    if not state_dict:
        return state_dict
    if not all(k.startswith(prefix) for k in state_dict.keys()):
        return state_dict
    return {k[len(prefix):]: v for k, v in state_dict.items()}


def _load_encoder_state_from_ds_rank0_model_states(model_states_path: Path):
    payload = torch.load(model_states_path, map_location="cpu")
    for key in ("module", "model", "state_dict"):
        if key in payload and isinstance(payload[key], dict):
            sd = payload[key]
            sd = _strip_prefix_if_present(sd, "module.")
            return sd
    raise RuntimeError(f"Unrecognized checkpoint format in {model_states_path}")


def export_encoder(checkpoint_root: Path, tag: str | None, out_path: Path):
    ckpt_dir = checkpoint_root
    if tag:
        ckpt_dir = checkpoint_root / tag

    # If user passed the tag folder directly, accept it.
    if ckpt_dir.is_file():
        raise ValueError("checkpoint_root must be a directory, not a file")
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    # Try ZeRO checkpoint conversion first (works for ZeRO-2/3).
    state_dict = None
    try:
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

        state_dict = get_fp32_state_dict_from_zero_checkpoint(str(checkpoint_root), tag=tag)
        state_dict = _strip_prefix_if_present(state_dict, "module.")
    except Exception:
        state_dict = None

    if state_dict is None:
        # Fallback: stage-0/1 checkpoint, use rank0 model states.
        model_states = ckpt_dir / "mp_rank_00_model_states.pt"
        if not model_states.exists():
            raise FileNotFoundError(f"Missing {model_states}")
        state_dict = _load_encoder_state_from_ds_rank0_model_states(model_states)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, out_path)


def main():
    parser = argparse.ArgumentParser(description="Export encoder weights from a DeepSpeed checkpoint.")
    parser.add_argument(
        "--checkpoint_dir",
        required=True,
        help="Training output directory (e.g. ./small-BESTRQ_distill-...)",
    )
    parser.add_argument(
        "--tag",
        default="stepFinal",
        help="Checkpoint tag folder name under checkpoint_dir (default: stepFinal)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output path for encoder state dict (.pt). Default: <checkpoint_dir>/encoder.pt",
    )
    args = parser.parse_args()

    checkpoint_dir = Path(os.path.expanduser(args.checkpoint_dir)).resolve()
    out = Path(args.out).resolve() if args.out else (checkpoint_dir / "encoder.pt")
    export_encoder(checkpoint_dir, args.tag, out)
    print(f"Saved encoder state dict to: {out}")


if __name__ == "__main__":
    main()

