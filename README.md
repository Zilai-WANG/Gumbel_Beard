# Gumbel-BEARD: Automatic Layer Selection for Self-Supervised Adaptation of Whisper in Low-Resource Domains

Official code for the Interspeech 2026 submission
**"Gumbel-BEARD: Automatic Layer Selection for Self-Supervised Adaptation of
Whisper in Low-Resource Domains."**

Gumbel-BEARD is a self-supervised continued-pretraining recipe that adapts a
pretrained [Whisper](https://github.com/openai/whisper) encoder to a new,
low-resource domain **without transcripts**. It builds on the BEARD objective
(BEST-RQ + self-distillation) and adds the paper's core contribution: instead of
hand-picking which encoder layer to supervise, Gumbel-BEARD **learns it
automatically** with a hard Gumbel-softmax over candidate layers, so the most
effective layers are selected dynamically during adaptation.

## Method

Given log-mel features, frames are randomly masked and the encoder is trained
with two complementary objectives:

1. **BEST-RQ** — a frozen random-projection quantiser turns the clean
   (un-noised) spectrogram into discrete code IDs; the encoder predicts these
   codes at the masked positions via a small projection head.
   (See [BEST-RQ](https://arxiv.org/abs/2202.01855).)
2. **Self-distillation** — a frozen copy of the original Whisper encoder acts as
   a teacher. The student is trained to match the teacher on the *unmasked*
   frames, both at the final layer (*outer* loss) and at an *inner* layer
   (*inner* loss), regularising the encoder so it does not drift away from its
   pretrained representations.

This BEST-RQ + distillation combination is the **BEARD** objective that
Gumbel-BEARD extends.

### Automatic layer selection

The *inner* layer that is supervised by BEST-RQ and inner distillation can be:

- **fixed** (`--layer_selection fixed`): supervise a single, manually chosen
  layer — the original BEARD setting; or
- **learned** (`--layer_selection learnable_gumbel`): learn
  a distribution over candidate layers and supervise their weighted mixture.

The **`learnable_gumbel`** mode is Gumbel-BEARD: it draws a (hard, straight-through)
Gumbel-softmax sample over candidate layers and anneals the temperature from
`--layer_gumbel_tau_start` to `--layer_gumbel_tau_end` over
`--layer_gumbel_anneal_steps` steps, so the selection sharpens toward a (near)
one-hot choice of the most useful layer as training progresses.

## Repository layout

| File | Purpose |
| --- | --- |
| `training.py` | Training entry point (DeepSpeed). Builds the student/teacher encoders, the quantiser, the data pipeline, and the training/eval loop. |
| `models.py` | `WhisperEncoderWithBESTRQ` (encoder + BEST-RQ head + layer selection) and `RandomProjectionQuantizer`. |
| `utils.py` | Dataset loaders for the supported input formats. |
| `export_encoder.py` | Convert a DeepSpeed checkpoint into a single encoder `state_dict` `.pt` file. |
| `pretrain.sh` | Example launch script. |

## Installation

Requires Python 3.10+ (the code uses `int | None` style type hints) and a
CUDA-capable GPU.

```bash
pip install -r requirements.txt
```

DeepSpeed may build CUDA extensions on first run. By default training uses
`torch.optim.AdamW` (`--ds_use_torch_adamw`) to avoid long fused-optimizer
builds.

## Data

Gumbel-BEARD is not tied to any particular corpus. Provide your in-domain audio
in one of two formats, selected with `--data_format`:

### `--data_format kaldi` (Kaldi-style directories)

Point `--train_dir` / `--dev_dir` at directories containing:

- `wav.scp` — `<utt_id> <path-or-kaldi-pipe>` per line (required)
- `text` — `<utt_id> <transcript>` per line (optional; pretraining ignores text)

Transcripts are not used by the objectives, so a `wav.scp`-only directory works
(dummy transcripts are filled in automatically).

### `--data_format segments` (segment metadata CSVs)

For corpora made of long recordings, pass `--metadata_dir` pointing at a
directory of CSVs (`<metadata>.csv` named by `--metadata`, plus `dev.csv`) whose
rows have `wav`, `start` and `duration` columns describing segments inside the
longer WAV files. These are streamed and sharded per GPU. `--audio_root` gives
the root for the source audio.

### Whisper weights

Provide a local Whisper directory via `--model_dir ./models/whisper-small.en`,
or download from the Hub by passing `--whisper small.en` (omit `--model_dir`).

## Usage

The simplest path is to edit and run the example script (Kaldi format):

```bash
MODEL_DIR=./models/whisper-small.en \
TRAIN_DIR=/path/to/train \
DEV_DIR=/path/to/dev \
WANDB_ENTITY=your_wandb_entity \
CUDA_VISIBLE_DEVICES=0 \
./pretrain.sh
```

Or invoke `training.py` directly with DeepSpeed:

```bash
deepspeed --master_port 29500 training.py \
  --model_dir ./models/whisper-small.en \
  --data_format kaldi \
  --train_dir /path/to/train \
  --dev_dir /path/to/dev \
  --batch_size 8 \
  --layer_sim 6 --num_codebooks 2048 \
  --layer_selection learnable_gumbel --layer_candidates all \
  --layer_gumbel_tau_start 5.0 --layer_gumbel_tau_end 0.1 \
  --layer_gumbel_anneal_steps 2500 --layer_gumbel_hard \
  --w_distil_inner 0.5 --distil_loss CosineEmbedding \
  --lr_schedule_mode two_group --lr_encoder_base 1e-5 --lr_new_base 5e-4 \
  --lr_warmup_steps 300 \
  --no-wandb
```

Run `python training.py --help` for the full list of options. A few notable ones:

- `--layer_selection {fixed,learnable_gumbel}` and
  `--layer_candidates` (`all`, `0-11`, or `0,3,6,9`). Use `learnable_gumbel` for
  Gumbel-BEARD.
- `--distil_loss {L1,CosineSimilarity,CosineEmbedding}`.
- `--lr_schedule_mode {single,two_group}` — `two_group` uses a lower base LR for
  the encoder (`--lr_encoder_base`) and a higher one for the new BEST-RQ /
  layer-selection params (`--lr_new_base`), both under a Noam schedule.
- `--batch_size` is the **per-GPU** micro-batch; `--global_batch_size` (default
  32) sets the effective batch across GPUs and gradient accumulation, from which
  the number of accumulation steps is derived.
- `--no_inner` / `--no_output` — ablate either distillation term.
- `--wandb` / `--no-wandb`, `--wandb_project`, `--wandb_entity`, `--wandb_mode`.

When `learnable_gumbel` is enabled, the learned per-layer weights, the argmax
(selected) layer and the current temperature are logged to stdout and Weights &
Biases under `LayerSelection/*`.

Checkpoints are written to a run directory derived from the model and settings
(e.g. `./small.en-BESTRQ_distill-kaldi-...`). A checkpoint is saved every 2000
optimizer steps; the best-by-validation-accuracy one is tracked (and the
previous best pruned), while non-improving checkpoints are left in place. At the
end a final checkpoint (`stepFinal`) plus an `encoder_final.pt` are saved.

## Exporting an encoder

To extract a plain encoder `state_dict` from a DeepSpeed checkpoint:

```bash
python export_encoder.py \
  --checkpoint_dir ./small.en-BESTRQ_distill-kaldi-... \
  --tag stepFinal \
  --out ./encoder.pt
```

The resulting `.pt` can be loaded into `WhisperEncoderWithBESTRQ` (or, after
dropping the BEST-RQ/layer-selection keys, into a standard Whisper encoder via
`load_state_dict(..., strict=False)`).

### Fine-tuning the adapted encoder

The whole point of Gumbel-BEARD is to produce a domain-adapted encoder that you
can drop into a standard Whisper model and fine-tune (e.g. for ASR) on your
labelled data. The SSL-only heads (`ln.`, `output_to_quant.`, `layer_logits`)
are not part of Whisper, so they are simply ignored with `strict=False`:

```python
from transformers import WhisperForConditionalGeneration
import torch

model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small.en")

# Load the adapted encoder weights into the original Whisper encoder.
adapted = torch.load("./encoder.pt", map_location="cpu")
missing, unexpected = model.model.encoder.load_state_dict(adapted, strict=False)
# `unexpected` will list the BEST-RQ / layer-selection keys, which are expected.

# `model` now has a domain-adapted encoder and the original decoder; fine-tune
# it on your transcribed dataset with your usual Whisper training pipeline.
```

You can then fine-tune the full model (or freeze the decoder and train only the
encoder/projection) on your downstream dataset.

## Pretrained models

ASR models adapted with Gumbel-BEARD and fine-tuned on the MyST children's
speech corpus are available on the Hugging Face Hub:

| Model | Base | MyST WER |
| --- | --- | --- |
| [Zilai2999/whisper-small.en-gumbel-beard](https://huggingface.co/Zilai2999/whisper-small.en-gumbel-beard) | `openai/whisper-small.en` | 8.5% |
| [Zilai2999/whisper-medium.en-gumbel-beard](https://huggingface.co/Zilai2999/whisper-medium.en-gumbel-beard) | `openai/whisper-medium.en` | 8.2% |

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition",
               model="Zilai2999/whisper-small.en-gumbel-beard")
print(asr("audio.wav")["text"])
```

## Citation

If you use this code, please cite the Gumbel-BEARD paper:

```bibtex
@inproceedings{gumbelbeard2026,
  title     = {Gumbel-BEARD: Automatic Layer Selection for Self-Supervised
               Adaptation of Whisper in Low-Resource Domains},
  booktitle = {Proc. Interspeech},
  year      = {2026},
}
```

This work builds on **BEARD** (BEST-RQ + self-distillation for Whisper encoder
adaptation); please also cite the original BEARD paper. 

## Acknowledgements

Gumbel-BEARD extends the [BEARD](https://arxiv.org/abs/2510.24570) which uses the
[BEST-RQ](https://arxiv.org/abs/2202.01855) quantiser and OpenAI's
[Whisper](https://github.com/openai/whisper) encoder.
