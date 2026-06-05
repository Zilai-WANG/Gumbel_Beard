"""BEARD pretraining entry point.

Self-supervised pretraining of a Whisper encoder that combines two objectives:

  * BEST-RQ: predict random-projection codebook IDs of masked log-mel frames.
  * Self-distillation: match a frozen copy of the pretrained Whisper encoder on
    unmasked frames (both at the final layer and at an inner layer).

The inner layer used for distillation / BEST-RQ can either be fixed
(``--layer_selection fixed``) or learned via an annealed Gumbel-softmax mixture
over candidate layers (``--layer_selection learnable_gumbel``).

Training is driven by DeepSpeed; launch with the ``deepspeed`` CLI (see
``pretrain.sh`` for an example).
"""

import argparse
from models import WhisperEncoderWithBESTRQ, RandomProjectionQuantizer
import torch
from transformers import (WhisperFeatureExtractor, 
                          WhisperForConditionalGeneration, 
                        )
from transformers.models.whisper.configuration_whisper import WhisperConfig
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from utils import load_segment_datasets_streaming, load_dataset_from_kaldi_dir
import numpy as np
import torch.distributed as dist
import deepspeed
from transformers import TrainingArguments
import random
import os
import shutil
from tqdm import tqdm
import time

device = None

def get_args():
    parser = argparse.ArgumentParser()

    # Data related arguments
    #
    # Gumbel-BEARD is dataset-agnostic. Two input formats are supported:
    #   * "kaldi"    : a directory with Kaldi-style `text` (optional) and
    #                  `wav.scp` files (loaded eagerly).
    #   * "segments" : metadata CSVs (<metadata>.csv, dev.csv) describing
    #                  start/duration segments inside long WAV files (streamed
    #                  and sharded per GPU).
    parser.add_argument(
        "--data_format",
        type=str,
        default="kaldi",
        choices=["kaldi", "segments"],
        help="Input data format: 'kaldi' (text + wav.scp dir) or 'segments' (metadata CSVs).",
    )

    # Arguments for the "kaldi" format.
    parser.add_argument(
        "--train_dir", type=str, help="Train dir containing Kaldi text and wav.scp", default="./data/train"
    )

    parser.add_argument(
        "--dev_dir", type=str, help="Dev dir containing Kaldi text and wav.scp", default="./data/dev"
    )

    # Arguments for the "segments" format.
    parser.add_argument(
        "--audio_root", type=str, help="Root directory of the source audio for the 'segments' format", default="./data/audio/"
    )

    parser.add_argument(
        "--metadata", type=str, help="Name of the train metadata CSV (without extension) for the 'segments' format", default="train"
    )

    parser.add_argument(
        "--metadata_dir",
        type=str,
        help="Directory holding metadata CSVs (<metadata>.csv and dev.csv) for the 'segments' format",
        default="./data/metadata",
    )

    parser.add_argument(
        "--attn_impl", type=str, help="Attention implementation for Whisper", default="eager", choices=["eager", "sdpa", "flash_attention_2"]
    )

    parser.add_argument(
        "--fp32", help="Disable fp16/bf16 and run in fp32", action="store_true", default=False
    )

    parser.add_argument(
        "--whisper", type=str, help="Which whisper model to use", default="small.en"
    )

    parser.add_argument(
        "--layer_sim", type=int, help="Layer to compute similarity and BEST-RQ from", default=6
    )

    parser.add_argument(
        "--layer_selection",
        type=str,
        default="fixed",
        choices=["fixed", "learnable_gumbel"],
        help="How to select encoder layer(s) for BEST-RQ (and inner distillation).",
    )

    parser.add_argument(
        "--layer_candidates",
        type=str,
        default="all",
        help="Candidate encoder layers (e.g. 'all', '0-11', or '0,3,6,9').",
    )

    parser.add_argument(
        "--layer_gumbel_tau_start",
        type=float,
        default=5.0,
        help="Initial Gumbel-Softmax temperature (learnable_gumbel only).",
    )

    parser.add_argument(
        "--layer_gumbel_tau_end",
        type=float,
        default=0.1,
        help="Final Gumbel-Softmax temperature (learnable_gumbel only).",
    )

    parser.add_argument(
        "--layer_gumbel_anneal_steps",
        type=int,
        default=2000,
        help="Number of optimizer steps to anneal tau from start to end (learnable_gumbel only).",
    )

    parser.add_argument(
        "--layer_gumbel_hard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use straight-through hard (one-hot) Gumbel-Softmax samples (learnable_gumbel only).",
    )

    parser.add_argument(
        "--num_codebooks", type=int, help="Size of the codebook", default=2048
    )

    parser.add_argument(
        "--distil_loss", type=str, help="Which distillation loss to use", default="CosineEmbedding", choices=["L1", "CosineSimilarity", "CosineEmbedding"]
    )

    parser.add_argument(
        "--w_distil_inner", type=float, help="Weight of the distillation loss", default=0.5
    )

    parser.add_argument(
        "--no_inner", help="Disables inner distillation", action='store_true', default=False
    )

    parser.add_argument(
        "--no_output", help="Disables output distillation", action='store_true', default=False
    )

    # Training parameters
    parser.add_argument(
        "--batch_size", type=int, help="Per-GPU micro-batch size", default=16
    )

    parser.add_argument(
        "--global_batch_size",
        type=int,
        default=32,
        help=(
            "Target effective batch size across all GPUs and gradient "
            "accumulation steps. The number of accumulation steps is derived "
            "from this, the per-GPU batch size and the world size."
        ),
    )

    parser.add_argument(
        "--stage", type=int, help="Deepspeed zero stage", default=1
    )

    parser.add_argument(
        "--lr", type=float, help="Learning rate", default=1e-5
    )

    parser.add_argument(
        "--lr_encoder_base",
        type=float,
        default=1e-5,
        help="Base LR for Whisper encoder parameters (used when --lr_schedule_mode=two_group).",
    )

    parser.add_argument(
        "--lr_new_base",
        type=float,
        default=5e-4,
        help="Base LR for new parameters (ln/output_to_quant/layer_logits) (used when --lr_schedule_mode=two_group).",
    )

    parser.add_argument(
        "--lr_warmup_steps",
        type=int,
        default=300,
        help="Warmup steps for Noam learning-rate schedule.",
    )

    parser.add_argument(
        "--lr_schedule_mode",
        type=str,
        default="two_group",
        choices=["single", "two_group"],
        help=(
            "LR scheduling mode: 'single' applies Noam LR (from --lr) to all params; "
            "'two_group' applies the same Noam scale to both groups, using --lr_encoder_base and --lr_new_base."
        ),
    )

    parser.add_argument(
        "--log_interval", type=int, help="Log every N optimizer steps", default=50
    )

    parser.add_argument(
        "--tqdm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable tqdm progress bars on rank 0.",
    )

    parser.add_argument(
        "--tqdm_mininterval",
        type=float,
        default=10.0,
        help="Minimum tqdm update interval in seconds (rank 0 only).",
    )

    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Weights & Biases logging on rank 0.",
    )

    parser.add_argument(
        "--wandb_project",
        type=str,
        default="beard",
        help="W&B project name.",
    )

    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="W&B entity (team/user).",
    )

    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default=None,
        help="Optional W&B run name.",
    )

    parser.add_argument(
        "--wandb_mode",
        type=str,
        default="offline",
        choices=["online", "offline", "disabled"],
        help="W&B mode (offline is recommended if you don't have network access).",
    )

    parser.add_argument(
        "--verify_loaded_weights",
        help="Verify loaded encoder weights (can be slow)",
        action="store_true",
        default=False,
    )

    parser.add_argument(
        "--precompute_features",
        help="Precompute Whisper log-mel features via datasets.map (can be huge on disk for large datasets)",
        action="store_true",
        default=False,
    )

    parser.add_argument(
        "--ds_use_torch_adamw",
        help="Use torch.optim.AdamW instead of DeepSpeed fused/CPU Adam (avoids long CUDA extension builds)",
        action="store_true",
        default=True,
    )

    parser.add_argument(
        "--debug", help="Set output directory to ./debug/", action='store_true', default=False
    )

    parser.add_argument(
        "--local", help="Will look for the pretrained Whisper model locally", action='store_true', default=False
    )

    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Local Whisper model directory (overrides --local/--whisper)",
    )

    parser.add_argument(
        "--hf_local_files_only",
        help="Do not try to reach HuggingFace Hub (use cache/local files only)",
        action="store_true",
        default=False,
    )

    parser.add_argument(
        "--hf_cache_dir",
        type=str,
        default=None,
        help="Optional HuggingFace cache dir for model loading",
    )

    parser.add_argument(
        "--bf16", help="Set to use BF16 instead of FP16 (only on A100)", action='store_true', default=False
    )

    parser.add_argument('--local_rank', type=int, default=-1, help='local rank passed from distributed launcher')

    args = parser.parse_args()

    return args


def parse_layer_candidates(spec: str, num_layers: int) -> list[int]:
    spec = (spec or "").strip().lower()
    if spec in ("all", "*"):
        return list(range(num_layers))

    def _clip(i: int) -> int:
        if not 0 <= i < num_layers:
            raise ValueError(f"Layer index {i} out of range [0, {num_layers - 1}]")
        return i

    if "-" in spec and "," not in spec:
        left, right = spec.split("-", 1)
        start = int(left.strip())
        end = int(right.strip())
        if end < start:
            start, end = end, start
        return [_clip(i) for i in range(start, end + 1)]

    if ":" in spec and "," not in spec:
        left, right = spec.split(":", 1)
        start = int(left.strip()) if left.strip() else 0
        end = int(right.strip()) if right.strip() else (num_layers - 1)
        if end < start:
            start, end = end, start
        return [_clip(i) for i in range(start, end + 1)]

    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(_clip(int(part)))
    if not out:
        raise ValueError(f"Invalid --layer_candidates: {spec!r}")
    return out

def noam_scale(step, warmup):
    # step: 1-based optimizer step count
    step = max(1, step)
    warmup = max(1, int(warmup))
    return min(step / warmup, (step ** -0.5) * (warmup ** 0.5))


def noam_lr(step, lr_initial, warmup):
    return float(lr_initial) * noam_scale(step, warmup)


def compute_distillation_losses(
    distillation_loss,
    distill_mask: torch.Tensor,
    student_last: torch.Tensor,
    teacher_last: torch.Tensor,
    student_inner: torch.Tensor | None = None,
    teacher_inner: torch.Tensor | None = None,
    student_candidates: torch.Tensor | None = None,  # (C, B, T, D)
    teacher_candidates: torch.Tensor | None = None,  # (C, B, T, D)
    layer_weights: torch.Tensor | None = None,  # (C,)
):
    # Note on the inner distillation when layer_weights is given (mixture mode):
    # here the inner loss is the weighted sum of per-candidate-layer distillation
    # losses, sum_c w_c * loss(student_c, teacher_c). This is deliberately NOT the
    # same as distilling the weighted-sum representation that BEST-RQ consumes in
    # WhisperEncoderWithBESTRQ.forward (loss(sum_c w_c*student_c, ...)); the two
    # objectives differ and both are intentional.
    distill_mask_f = distill_mask.float()
    denom_bt = distill_mask_f.sum().clamp_min(1.0)

    if isinstance(distillation_loss, torch.nn.L1Loss):
        w_bt1 = distill_mask_f.unsqueeze(-1)  # (B, T, 1)
        outer = (w_bt1 * (student_last.float() - teacher_last.float()).abs()).sum() / denom_bt

        if layer_weights is None:
            inner = (w_bt1 * (student_inner.float() - teacher_inner.float()).abs()).sum() / denom_bt
            return inner, outer

        diff = (student_candidates.float() - teacher_candidates.float()).abs()  # (C, B, T, D)
        per_layer = (distill_mask_f.view(1, *distill_mask_f.shape, 1) * diff).sum(dim=(1, 2, 3)) / denom_bt
        inner = (layer_weights.float() * per_layer).sum()
        return inner, outer

    if isinstance(distillation_loss, torch.nn.CosineSimilarity):
        cs = torch.nn.functional.cosine_similarity(student_last.float(), teacher_last.float(), dim=-1)  # (B, T)
        outer = ((1.0 - cs) * distill_mask_f).sum() / denom_bt

        if layer_weights is None:
            cs = torch.nn.functional.cosine_similarity(student_inner.float(), teacher_inner.float(), dim=-1)  # (B, T)
            inner = ((1.0 - cs) * distill_mask_f).sum() / denom_bt
            return inner, outer

        cs = torch.nn.functional.cosine_similarity(student_candidates.float(), teacher_candidates.float(), dim=-1)  # (C, B, T)
        per_layer = ((1.0 - cs) * distill_mask_f.view(1, *distill_mask_f.shape)).sum(dim=(1, 2)) / denom_bt
        inner = (layer_weights.float() * per_layer).sum()
        return inner, outer

    if isinstance(distillation_loss, torch.nn.CosineEmbeddingLoss):
        m_flat = distill_mask.reshape(-1)

        def _masked_cos_emb_loss(s: torch.Tensor, t: torch.Tensor):
            s_flat = s.float().reshape(-1, s.size(-1))
            t_flat = t.float().reshape(-1, t.size(-1))
            if not m_flat.any():
                return s_flat.new_zeros(())
            s_sel = s_flat[m_flat]
            t_sel = t_flat[m_flat]
            y = s_sel.new_ones(s_sel.size(0))
            return distillation_loss(s_sel, t_sel, y)

        outer = _masked_cos_emb_loss(student_last, teacher_last)

        if layer_weights is None:
            inner = _masked_cos_emb_loss(student_inner, teacher_inner)
            return inner, outer

        losses = []
        for i in range(student_candidates.size(0)):
            losses.append(_masked_cos_emb_loss(student_candidates[i], teacher_candidates[i]))
        per_layer = torch.stack(losses, dim=0)
        inner = (layer_weights.float() * per_layer).sum()
        return inner, outer

    raise ValueError(f"Unsupported distillation loss: {type(distillation_loss)}")

# get the deepspeed configuration
def get_ds_config(args):
    world_size = torch.distributed.get_world_size()
    micro_batch = args.batch_size

    # Derive gradient accumulation from the requested global batch size, then set
    # train_batch_size to the *realised* total so that DeepSpeed's invariant
    # (train_batch_size == micro_batch * grad_accum * world_size) always holds,
    # for any batch_size / GPU-count combination.
    grad_accum = max(1, args.global_batch_size // (micro_batch * world_size))
    train_batch_size = micro_batch * grad_accum * world_size
    if train_batch_size != args.global_batch_size and torch.distributed.get_rank() == 0:
        print(
            f"[WARN] Requested --global_batch_size {args.global_batch_size} is not a multiple of "
            f"batch_size ({micro_batch}) * world_size ({world_size}); using {train_batch_size} instead.",
            flush=True,
        )

    ds_config = {
        "train_micro_batch_size_per_gpu": micro_batch,
        "train_batch_size": train_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "zero_optimization": {
            "stage": args.stage,
        },
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": args.lr,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": 0.01,
            },
        },
        "gradient_clipping": 1.0,
    }

    if args.fp32:
        ds_config["fp16"] = {"enabled": False}
        ds_config["bf16"] = {"enabled": False}
    elif not args.bf16:
        ds_config["fp16"] = {
            "enabled": True,
            "initial_scale_power": 13,
            "loss_scale_window": 500,
            "hysteresis": 2,
            "min_loss_scale": 1
        }
        ds_config["bf16"] = {
            "enabled": False,
        }
    else: 
        ds_config["fp16"] = {
            "enabled": False,
        }
        ds_config["bf16"] = {
            "enabled": True,
        }

    return ds_config


if __name__ == "__main__":
    args = get_args()

    deepspeed.init_distributed(dist_backend="nccl", init_method="env://")
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    torch.manual_seed(53)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(53)

    if dist.is_initialized():
        rank = dist.get_rank()
        if rank == 0:
            print(
                f"[Device] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
                f"local_rank={local_rank} current_device={torch.cuda.current_device()} "
                f"name={torch.cuda.get_device_name(torch.cuda.current_device())}",
                flush=True,
            )

    if dist.get_rank() == 0:
        print("[Init] Building dataset", flush=True)

    if args.data_format == "segments":
        data_desc = f'segments-{args.metadata}'
        audio_root = args.audio_root
    else:
        data_desc = 'kaldi'
        audio_root = ""

    hf_local_only = args.hf_local_files_only or args.local or (args.model_dir is not None)
    if args.model_dir:
        mdl = args.model_dir
    elif args.local:
        mdl = os.path.join("./models", f"whisper-{args.whisper}")
    else:
        mdl = f'openai/whisper-{args.whisper}'

    opd = './' + args.whisper + '-BESTRQ_distill' + f'-{args.data_format}'

    if args.layer_selection != "fixed":
        opd = opd + f'-layerSel{args.layer_selection}-cands{args.layer_candidates}'

        if args.layer_gumbel_hard:
            opd = opd + f'-gumbel_hard'
        else:
            opd = opd + f'-gumbel_soft'

    opd = opd + f'-distil{args.w_distil_inner}-{args.distil_loss}'

    if args.metadata != "train":
        opd = opd + f'-{args.metadata}'

    if args.no_inner:
        opd = opd + f'-no_inner'

    if args.no_output:
        opd = opd + f'-no_output'
        

    if args.debug:
        opd = './debug'

    print('Training Model   : {}'.format(mdl))
    print('Data format      : {}'.format(data_desc))
    print('Audio root       : {}'.format(audio_root))
    print('Output Dir.      : {}'.format(opd))

    wandb_run = None
    if args.wandb and dist.get_rank() == 0 and args.wandb_mode != "disabled":
        try:
            import wandb  # type: ignore

            wandb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_run_name,
                config=vars(args),
                dir=opd,
                mode=args.wandb_mode,
            )
        except Exception as e:
            print(f"[WARN] Failed to initialize wandb; continuing without it: {e}", flush=True)
            wandb_run = None

    if args.data_format == "segments":
        stream_ds_train, stream_ds_dev = load_segment_datasets_streaming(
            data_dir=audio_root,
            train_metadata_path=os.path.join(args.metadata_dir, f"{args.metadata}.csv"),
            dev_metadata_path=os.path.join(args.metadata_dir, "dev.csv"),
            sample_rate=16_000)
    else:
        train_text = os.path.join(args.train_dir, "text")
        train_wav = os.path.join(args.train_dir, "wav.scp")
        dev_text = os.path.join(args.dev_dir, "text")
        dev_wav = os.path.join(args.dev_dir, "wav.scp")
        stream_ds_train = load_dataset_from_kaldi_dir(
            text_path=train_text,
            wav_scp_path=train_wav,
            split="train",
            validation_split=None,
            sample_rate=16_000)["train"]
        stream_ds_dev = load_dataset_from_kaldi_dir(
            text_path=dev_text,
            wav_scp_path=dev_wav,
            split="validation",
            validation_split=None,
            sample_rate=16_000)["validation"]

        if dist.is_initialized():
            stream_ds_train = stream_ds_train.shard(num_shards=dist.get_world_size(), index=dist.get_rank())
            stream_ds_dev = stream_ds_dev.shard(num_shards=dist.get_world_size(), index=dist.get_rank())

    print(stream_ds_train)
    print(stream_ds_dev)

    feature_extractor = WhisperFeatureExtractor.from_pretrained(
        mdl, cache_dir=args.hf_cache_dir, local_files_only=hf_local_only
    )

    @dataclass
    class LogMelFeaturePrepper:
        feature_extractor: WhisperFeatureExtractor

        def __call__(self, batch):
            audio = batch["audio"]

            if 'audio_start' in batch and 'audio_end' in batch:
                audio["array"] = audio["array"][int(audio["sampling_rate"] * batch["audio_start"]):int(audio["sampling_rate"] * batch["audio_end"])]

            # compute log-Mel input features from input audio array
            batch["input_features"] = self.feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]

            return batch

    # The streaming "segments" format precomputes features via dataset.map;
    # the eager "kaldi" format computes them lazily in the data collator unless
    # --precompute_features is set.
    do_precompute = (args.data_format == "segments") or args.precompute_features
    if do_precompute:
        if dist.get_rank() == 0:
            print("[Init] Computing Whisper log-mel features (dataset.map)", flush=True)
        stream_ds_train = stream_ds_train.map(LogMelFeaturePrepper(feature_extractor), batched=False)
        stream_ds_dev = stream_ds_dev.map(LogMelFeaturePrepper(feature_extractor), batched=False)
    else:
        if dist.get_rank() == 0:
            print("[Init] Skipping dataset.map; computing log-mel features in data collator", flush=True)

    print(stream_ds_train)
    print(stream_ds_dev)

    @dataclass
    class DataCollatorSpeechSeq2SeqWithPadding:
        feature_extractor: Any
        target_len = 3000

        def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
            input_features = []
            for feature in features:
                if "input_features" in feature:
                    feats = feature["input_features"]
                else:
                    audio = feature["audio"]
                    feats = self.feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
                input_features.append({"input_features": feats})

            masks = []
            for feature in input_features:
                feature_tens = torch.tensor(feature["input_features"], dtype=torch.float32)
                seq_len = feature_tens.shape[-1]
                mask = np.zeros(seq_len, dtype=bool)
                num_mask = int(0.1 * seq_len + random.random())
                # make sure there is at least 1 mask
                if num_mask == 0:
                    num_mask = 1
                permutation = torch.randperm(seq_len // 4) * 4
                selected_indices = permutation[:num_mask]
                selected_indices, _ = selected_indices.sort()
                for start in selected_indices:
                    start = int(start.item())
                    mask[start:start+4] = True
                masks.append(torch.tensor(mask, dtype=torch.bool))

            # Pad masks to the max sequence length in the batch
            max_len = max(mask.size(0) for mask in masks)
            padded_masks = torch.stack([torch.nn.functional.pad(m, (0, max_len - m.size(0)), value=False) for m in masks])
            mask = padded_masks

            # Pad input_features
            for feature in input_features:
                arr = np.array(feature["input_features"])
                feature["input_features"] = torch.from_numpy(arr)
                seq_len = feature['input_features'].shape[1]
                if seq_len < self.target_len:
                    pad_size = self.target_len - seq_len
                    feature['input_features'] = torch.nn.functional.pad(
                        feature['input_features'], (0, pad_size), value=0
                    )
                elif seq_len > self.target_len:
                    feature['input_features'] = feature['input_features'][:, :self.target_len]

            batch = self.feature_extractor.pad(input_features, return_tensors="pt")

            seq_len = mask.shape[-1]
            pad_size = self.target_len - seq_len
            mask = torch.nn.functional.pad(
                    mask, (0, pad_size), value=0
                )


            batch["mask"] = mask

            return batch

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(feature_extractor=feature_extractor)

    config = WhisperConfig.from_pretrained(
        mdl, cache_dir=args.hf_cache_dir, local_files_only=hf_local_only
    )
    try:
        config.attn_implementation = args.attn_impl
    except Exception:
        pass

    if dist.get_rank() == 0:
        print("[Init] Loading pretrained Whisper weights", flush=True)

    candidate_layers = parse_layer_candidates(args.layer_candidates, config.encoder_layers)
    use_layer_mixture = args.layer_selection != "fixed"

    encoder_student = WhisperEncoderWithBESTRQ(
        config,
        layer_to_compute_similarity=args.layer_sim,
        num_codebooks=args.num_codebooks,
        layer_selection=args.layer_selection,
        candidate_layers=candidate_layers,
        gumbel_tau=args.layer_gumbel_tau_start,
        gumbel_hard=args.layer_gumbel_hard,
        return_candidate_hidden_states=use_layer_mixture,
    )
    encoder_teacher = WhisperEncoderWithBESTRQ(
        config,
        layer_to_compute_similarity=args.layer_sim,
        layer_selection="fixed",
        candidate_layers=candidate_layers,
        return_candidate_hidden_states=use_layer_mixture,
    )
    t0 = time.time()
    model = WhisperForConditionalGeneration.from_pretrained(
        mdl,
        attn_implementation=args.attn_impl,
        cache_dir=args.hf_cache_dir,
        local_files_only=hf_local_only,
    )
    if dist.get_rank() == 0:
        print(f"[Init] Loaded pretrained Whisper in {time.time() - t0:.1f}s", flush=True)
    encoder_state = model.model.encoder.state_dict()
    student_incompat = encoder_student.load_state_dict(encoder_state, strict=False)
    teacher_incompat = encoder_teacher.load_state_dict(encoder_state, strict=False)
    del model

    if dist.get_rank() == 0:
        unexpected = set(student_incompat.unexpected_keys) | set(teacher_incompat.unexpected_keys)
        missing = set(student_incompat.missing_keys) | set(teacher_incompat.missing_keys)
        # These are expected: SSL-specific modules only exist on WhisperEncoderWithBESTRQ.
        expected_missing_prefixes = ("ln.", "output_to_quant.", "layer_logits")
        missing_unexpected = sorted([k for k in missing if not k.startswith(expected_missing_prefixes)])
        if unexpected:
            print(f"[WARN] Unexpected keys while loading encoder weights: {sorted(unexpected)[:10]}", flush=True)
        if missing_unexpected:
            print(f"[WARN] Missing encoder weights (unexpected): {missing_unexpected[:10]}", flush=True)

    if args.verify_loaded_weights:
        if dist.get_rank() == 0:
            print("[Init] Verifying encoder weights (can be slow)", flush=True)
        for (name_s, param_s), (name_t, param_t) in zip(
            encoder_student.named_parameters(), encoder_teacher.named_parameters()
        ):
            assert torch.allclose(param_s, param_t, atol=1e-6), f"Parameter mismatch: {name_s} vs {name_t}"


    random_projection_quantizer = RandomProjectionQuantizer(input_features_dim=160, num_codebooks=args.num_codebooks, codebook_size=16)

    bestrq_loss = torch.nn.CrossEntropyLoss()

    if args.distil_loss == "CosineSimilarity":
        distillation_loss = torch.nn.CosineSimilarity(dim=-1)
    elif args.distil_loss == "CosineEmbedding":
        distillation_loss = torch.nn.CosineEmbeddingLoss()
    elif args.distil_loss == "L1":
        distillation_loss = torch.nn.L1Loss()

    ds_config = get_ds_config(args)

    _ = TrainingArguments(output_dir="./", deepspeed=ds_config)

    # --- build param groups BEFORE deepspeed.initialize ---
    enc_params, proj_params = [], []
    for name, p in encoder_student.named_parameters():
        if not p.requires_grad:
            continue
        # projection head = the LN + the linear that produce logits for codes
        if name.startswith("output_to_quant") or name.startswith("ln.") or name.startswith("layer_logits"):
            proj_params.append(p)         # higher LR
        else:
            enc_params.append(p)          # lower LR

    param_groups = [
        {"name": "encoder", "params": enc_params, "lr": args.lr_encoder_base, "weight_decay": 0.01},
        {"name": "new", "params": proj_params, "lr": args.lr_new_base, "weight_decay": 0.0},
    ]

    if dist.get_rank() == 0:
        print("[Init] Initializing DeepSpeed (may compile extensions on first run)", flush=True)

    ds_init_t0 = time.time()
    ds_optimizer = None
    if args.ds_use_torch_adamw:
        ds_optimizer = torch.optim.AdamW(param_groups)
        ds_config = dict(ds_config)
        ds_config.pop("optimizer", None)

    model_engine, optimizer, _, _ = deepspeed.initialize(
        args=args,
        model=encoder_student,
        model_parameters=param_groups,   # <-- per-group LRs live here
        optimizer=ds_optimizer,
        config=ds_config
    )
    model_engine.train()

    if dist.get_rank() == 0:
        print(f"[Init] DeepSpeed initialized in {time.time() - ds_init_t0:.1f}s; starting training loop", flush=True)

    encoder_teacher.to(device)
    encoder_teacher.eval()
    for param in encoder_teacher.parameters():
        param.requires_grad = False

    random_projection_quantizer.to(device)
    random_projection_quantizer.eval()
    for param in random_projection_quantizer.parameters():
        param.requires_grad = False

    max_epochs = 1 # You may want to train for more epochs

    global_step = 0
    
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()

    # Need sampler for Distributed Training
    train_loader = torch.utils.data.DataLoader(
        stream_ds_train,
        batch_size=args.batch_size,
        num_workers=4,#1
        shuffle=True,
        pin_memory=True,
        prefetch_factor=2,
        collate_fn=data_collator,
    )

    dev_loader = torch.utils.data.DataLoader(
        stream_ds_dev,
        batch_size=args.batch_size,
        num_workers=4,#1
        pin_memory=True,
        prefetch_factor=2,
        collate_fn=data_collator,
    )

    log_interval = args.log_interval
    window_sum = 0.0
    window_sum_bestrq = 0.0
    window_sum_distill_inner = 0.0
    window_sum_distill_outer = 0.0
    window_sum_accuracy = 0.0
    window_count = 0
    optimizer_step = 0
    last_layer_weights_for_log = None
    last_tau_for_log = None

    dist.barrier()
    print(f"[Rank {rank}] Starting training loop", flush=True)
    for epoch in range(max_epochs):

        train_iter = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Epoch {epoch+1}/{max_epochs}",
            disable=(model_engine.global_rank != 0) or (not args.tqdm),
            mininterval=float(args.tqdm_mininterval),
        )
        for batch_idx, batch in train_iter:
            input_features = batch["input_features"].to(device)  # (B, 80, 3000)
            B, F, L = input_features.shape

            mask = batch["mask"].to(device)  # (B, 3000)
            # Downsample mask for quantization loss (assuming downsampling by factor 2)
            down_sampled_mask = mask.view(B, L // 2, 2).any(dim=-1) # (B, 1500)

            masked_input_features = input_features.clone().permute(0, 2, 1)  # (B, 3000, 80)

            noise = torch.normal(
                mean=0,
                std=0.1,
                size=masked_input_features.shape,
                device=device,
            )
            masked_input_features = torch.where(mask.unsqueeze(-1), noise, masked_input_features)
            masked_input_features = masked_input_features.permute(0, 2, 1) # (B, 80, 3000)

            # Forward pass
            if args.layer_selection == "learnable_gumbel":
                if args.layer_gumbel_anneal_steps <= 0:
                    tau = args.layer_gumbel_tau_end
                else:
                    progress = min(1.0, optimizer_step / args.layer_gumbel_anneal_steps)
                    tau = args.layer_gumbel_tau_start + (args.layer_gumbel_tau_end - args.layer_gumbel_tau_start) * progress
                model_engine.module.set_gumbel_tau(tau)
                last_tau_for_log = tau

            if not args.fp32:
                masked_input_features = masked_input_features.to(dtype=torch.half)
            (
                last_layer_hidden_states,
                inner_layer_hidden_states,
                after_quant_layer,
                student_candidate_hidden_states,
                layer_weights,
            ) = model_engine(masked_input_features)
            if layer_weights is not None:
                last_layer_weights_for_log = layer_weights.detach().float()

            with torch.no_grad():
                # Get teacher's output
                (
                    last_layer_hidden_states_teacher,
                    inner_layer_hidden_states_teacher,
                    _,
                    teacher_candidate_hidden_states,
                    _,
                ) = encoder_teacher(input_features)

                # Quantize original spectro
                feats_for_quant = input_features.permute(0, 2, 1).contiguous() # (B, 3000, 80)
                feats_for_quant = feats_for_quant.view(B, L // 2, 2 * F) # (B, 1500, 160)
                targets_quantized = random_projection_quantizer(feats_for_quant) # (B, 1500)

            # Compute losses
            # 1. BEST-RQ loss
            bestrq_pred = after_quant_layer[down_sampled_mask]
            bestrq_target = targets_quantized[down_sampled_mask]
            loss_bestrq = bestrq_loss(bestrq_pred.float(), bestrq_target)

            # 2. Distillation loss
            distill_mask = ~down_sampled_mask                         # (B, T) -> unmasked only
            if use_layer_mixture:
                inner_loss_distillation, outer_loss_distillation = compute_distillation_losses(
                    distillation_loss=distillation_loss,
                    distill_mask=distill_mask,
                    student_last=last_layer_hidden_states,
                    teacher_last=last_layer_hidden_states_teacher,
                    student_candidates=student_candidate_hidden_states,
                    teacher_candidates=teacher_candidate_hidden_states,
                    layer_weights=layer_weights,
                )
            else:
                inner_loss_distillation, outer_loss_distillation = compute_distillation_losses(
                    distillation_loss=distillation_loss,
                    distill_mask=distill_mask,
                    student_last=last_layer_hidden_states,
                    teacher_last=last_layer_hidden_states_teacher,
                    student_inner=inner_layer_hidden_states,
                    teacher_inner=inner_layer_hidden_states_teacher,
                )

            if args.no_inner:
                inner_loss_distillation = inner_loss_distillation * 0

            if args.no_output:
                outer_loss_distillation = outer_loss_distillation * 0

            # 3. Total loss
            loss = loss_bestrq + inner_loss_distillation * args.w_distil_inner + outer_loss_distillation * args.w_distil_inner * 0.1
            
            # Backward and optimize
            model_engine.backward(loss)
            model_engine.step()

            # Compute metrics
            _, predicted = torch.max(bestrq_pred, dim=1)
            accuracy = 100 * ((predicted == bestrq_target).sum().item() / bestrq_target.size(0))

            window_sum += loss.detach().float().item()
            window_sum_bestrq += loss_bestrq.detach().float().item()
            window_sum_distill_inner += inner_loss_distillation.detach().float().item()
            window_sum_distill_outer += outer_loss_distillation.detach().float().item()
            window_sum_accuracy += accuracy
            window_count += 1

            if model_engine.is_gradient_accumulation_boundary():
                optimizer_step += 1

                scale = noam_scale(optimizer_step, args.lr_warmup_steps)
                if args.lr_schedule_mode == "two_group":
                    for pg in model_engine.optimizer.param_groups:
                        name = pg.get("name", "")
                        if name == "encoder":
                            pg["lr"] = float(args.lr_encoder_base) * scale
                        elif name == "new":
                            pg["lr"] = float(args.lr_new_base) * scale
                        else:
                            pg["lr"] = float(args.lr) * scale
                else:
                    new_lr = float(args.lr) * scale
                    for pg in model_engine.optimizer.param_groups:
                        pg["lr"] = new_lr

                if (optimizer_step % log_interval == 0) and (model_engine.global_rank == 0):
                    avg_loss = window_sum / max(1, window_count)
                    avg_loss_bestrq = window_sum_bestrq / max(1, window_count)
                    avg_loss_distill_inner = window_sum_distill_inner / max(1, window_count)
                    avg_loss_distill_outer = window_sum_distill_outer / max(1, window_count)
                    avg_accuracy = window_sum_accuracy / max(1, window_count)

                    print(f"Epoch [{epoch+1}/{max_epochs}], Step [{optimizer_step}], Loss: {avg_loss:.4f}, Loss BEST-RQ: {avg_loss_bestrq:.4f}, Loss Distillation (Inner): {avg_loss_distill_inner:.4f}, Loss Distillation (Outer): {avg_loss_distill_outer:.4f}, Accuracy: {avg_accuracy:.2f}")

                    wandb_payload = {
                        "Train/loss_total": avg_loss,
                        "Train/loss_best_rq": avg_loss_bestrq,
                        "Train/loss_distillation_inner": avg_loss_distill_inner,
                        "Train/loss_distillation_outer": avg_loss_distill_outer,
                        "Train/accuracy": avg_accuracy,
                    }
                    for i, pg in enumerate(model_engine.optimizer.param_groups):
                        name = pg.get("name") or f"group{i}"
                        if "lr" in pg:
                            wandb_payload[f"LR/{name}"] = float(pg["lr"])
                    if use_layer_mixture and last_layer_weights_for_log is not None:
                        lw = last_layer_weights_for_log.detach().cpu().tolist()
                        pairs = " ".join(f"{layer}:{lw[i]:.4f}" for i, layer in enumerate(candidate_layers))
                        argmax_i = int(max(range(len(lw)), key=lambda i: lw[i]))
                        msg = f"[LayerSelection] step={optimizer_step}"
                        if args.layer_selection == "learnable_gumbel" and last_tau_for_log is not None:
                            msg += f" tau={last_tau_for_log:.4f}"
                        msg += f" argmax_layer={candidate_layers[argmax_i]} weights=({pairs})"
                        print(msg, flush=True)
                        for i, layer_idx in enumerate(candidate_layers):
                            wandb_payload[f"LayerSelection/w_{layer_idx}"] = float(lw[i])
                        wandb_payload["LayerSelection/argmax_layer"] = float(candidate_layers[argmax_i])
                        if last_tau_for_log is not None:
                            wandb_payload["LayerSelection/tau"] = float(last_tau_for_log)

                    if wandb_run is not None:
                        import wandb  # type: ignore

                        wandb.log(wandb_payload, step=optimizer_step)

                    window_sum, window_sum_bestrq, window_sum_distill_inner, window_sum_distill_outer, window_sum_accuracy, window_count = 0.0, 0.0, 0.0, 0.0, 0.0, 0

            global_step += 1

            if (
                model_engine.is_gradient_accumulation_boundary()
                and optimizer_step > 0
                and optimizer_step % 2000 == 0
            ):
                model_engine.save_checkpoint(opd, tag=f"step{optimizer_step}")

                model_engine.eval()
                ce_sum_local = torch.zeros(1, device=device, dtype=torch.float32)
                nmask_local  = torch.zeros(1, device=device, dtype=torch.long)
                correct_local= torch.zeros(1, device=device, dtype=torch.long)

                for batch_idx, batch in enumerate(dev_loader):
                    with torch.no_grad():
                        input_features = batch["input_features"].to(device)  # (B, 80, 3000)
                        B, F, L = input_features.shape

                        mask = batch["mask"].to(device)  # (B, 3000)
                        # Downsample mask for quantization loss (assuming downsampling by factor 2)
                        down_sampled_mask = mask.view(B, L // 2, 2).any(dim=-1) # (B, 1500)

                        masked_input_features = input_features.clone().permute(0, 2, 1)  # (B, 3000, 80)

                        noise = torch.normal(
                            mean=0,
                            std=0.1,
                            size=masked_input_features.shape,
                            device=device,
                        )
                        masked_input_features = torch.where(mask.unsqueeze(-1), noise, masked_input_features)
                        masked_input_features = masked_input_features.permute(0, 2, 1) # (B, 80, 3000)

                        # Forward pass
                        if not args.fp32:
                            masked_input_features = masked_input_features.to(dtype=torch.half)
                        (
                            last_layer_hidden_states,
                            inner_layer_hidden_states,
                            after_quant_layer,
                            student_candidate_hidden_states,
                            layer_weights,
                        ) = model_engine(masked_input_features)

                        with torch.no_grad():
                            # Get teacher's output
                            (
                                last_layer_hidden_states_teacher,
                                inner_layer_hidden_states_teacher,
                                _,
                                teacher_candidate_hidden_states,
                                _,
                            ) = encoder_teacher(input_features)

                            # Quantize original spectro
                            feats_for_quant = input_features.permute(0, 2, 1).contiguous() # (B, 3000, 80)
                            feats_for_quant = feats_for_quant.view(B, L // 2, 2 * F) # (B, 1500, 160)
                            targets_quantized = random_projection_quantizer(feats_for_quant) # (B, 1500, 160)

                        # Compute losses
                        # 1. BEST-RQ loss
                        bestrq_pred = after_quant_layer[down_sampled_mask]
                        bestrq_target = targets_quantized[down_sampled_mask]
                        loss_bestrq = bestrq_loss(bestrq_pred.float(), bestrq_target)

                        # 2. Distillation loss
                        distill_mask = ~down_sampled_mask                         # (B, T) -> unmasked only
                        if use_layer_mixture:
                            inner_loss_distillation, outer_loss_distillation = compute_distillation_losses(
                                distillation_loss=distillation_loss,
                                distill_mask=distill_mask,
                                student_last=last_layer_hidden_states,
                                teacher_last=last_layer_hidden_states_teacher,
                                student_candidates=student_candidate_hidden_states,
                                teacher_candidates=teacher_candidate_hidden_states,
                                layer_weights=layer_weights,
                            )
                        else:
                            inner_loss_distillation, outer_loss_distillation = compute_distillation_losses(
                                distillation_loss=distillation_loss,
                                distill_mask=distill_mask,
                                student_last=last_layer_hidden_states,
                                teacher_last=last_layer_hidden_states_teacher,
                                student_inner=inner_layer_hidden_states,
                                teacher_inner=inner_layer_hidden_states_teacher,
                            )

                        if args.no_inner:
                            inner_loss_distillation = inner_loss_distillation * 0

                        if args.no_output:
                            outer_loss_distillation = outer_loss_distillation * 0

                        # 3. Total loss
                        loss = loss_bestrq + inner_loss_distillation * args.w_distil_inner + outer_loss_distillation * args.w_distil_inner * 0.1

                        ce_sum_local += loss
                        nmask_local += torch.tensor([bestrq_target.numel()], device=device, dtype=torch.long)
                        correct_local += (bestrq_pred.argmax(dim=1) == bestrq_target).sum().to(torch.long)

                dist.all_reduce(ce_sum_local,  op=dist.ReduceOp.SUM)
                dist.all_reduce(nmask_local,   op=dist.ReduceOp.SUM)
                dist.all_reduce(correct_local, op=dist.ReduceOp.SUM)

                ce_mean_global = (ce_sum_local / nmask_local.clamp_min(1)).item()
                acc_global     = (correct_local.float() / nmask_local.float()).item()

                if model_engine.global_rank == 0:
                    print(f"[Eval] Validation Loss (global): {ce_mean_global:.4f}")
                    print(f"[Eval] Validation Accuracy (global): {100 * acc_global:.4f}%")
                    if wandb_run is not None:
                        import wandb  # type: ignore

                        wandb.log(
                            {"Eval/loss_total": ce_mean_global, "Eval/accuracy": acc_global},
                            step=optimizer_step,
                        )
                    
                    # Save only the best checkpoint (by eval accuracy)
                    if not hasattr(model_engine, "best_eval_acc"):
                        model_engine.best_eval_acc = 0.0
                        model_engine.best_ckpt_tag = None

                    if acc_global > model_engine.best_eval_acc:
                        model_engine.best_eval_acc = acc_global
                        # Remove previous best checkpoint if it exists
                        if model_engine.best_ckpt_tag is not None:
                            prev_ckpt_dir = os.path.join(opd, model_engine.best_ckpt_tag)
                            if os.path.exists(prev_ckpt_dir):
                                shutil.rmtree(prev_ckpt_dir)
                        model_engine.best_ckpt_tag = f"step{optimizer_step}"
                
                model_engine.train()


model_engine.save_checkpoint(opd, tag=f"stepFinal")

# --- Export final encoder state_dict as a single .pt file (rank 0) ---
if dist.get_rank() == 0:
    try:
        final_out = os.path.join(opd, "encoder_final.pt")
        torch.save(model_engine.module.state_dict(), final_out)
        print(f"[Export] Final encoder saved to: {final_out}", flush=True)
    except Exception as e:
        print(f"[WARN] Final encoder export failed: {e}", flush=True)

if "wandb_run" in globals() and wandb_run is not None:
    try:
        import wandb  # type: ignore

        wandb.finish()
    except Exception:
        pass
