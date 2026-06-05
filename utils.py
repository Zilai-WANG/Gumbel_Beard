"""Dataset loading helpers for BEARD pretraining.

Two input formats are supported out of the box:

  * Kaldi-style directories (a ``text`` and a ``wav.scp`` file), loaded eagerly
    via :func:`load_dataset_from_kaldi_dir`.
  * Metadata CSVs describing segments inside long WAV files, loaded as sharded
    streaming datasets via :func:`load_segment_datasets_streaming`.
"""

import pandas as pd
from datasets import Dataset, DatasetDict, Audio, Features
import torch.distributed as dist
from pathlib import Path
import soundfile as sf

SAMPLE_RATE = 16000  # Whisper expects 16 kHz audio.


def _resolve_wav_scp_entry(wav_entry):
    """Resolve a Kaldi ``wav.scp`` value to a plain audio path.

    Kaldi entries may be either a path or a pipe command such as
    ``sph2pipe -f wav foo.sph |``. In the latter case we take the last token of
    the command before the pipe, which is conventionally the source file.
    """
    if "|" not in wav_entry:
        return wav_entry
    left = wav_entry.split("|", 1)[0].strip()
    if not left:
        return wav_entry
    parts = left.split()
    return parts[-1] if parts else wav_entry


def load_dataset_from_kaldi_dir(text_path,
                                wav_scp_path,
                                split="train",
                                sample_rate=SAMPLE_RATE,
                                debug=False,
                                debug_n=100,
                                validation_split=0.1,
                                seed=42):
    """Load a Kaldi-style data directory into a ``DatasetDict``.

    Reads ``wav_scp_path`` (utterance id -> audio path) and, when present,
    ``text_path`` (utterance id -> transcript). BEARD pretraining only uses the
    audio, so a directory with just ``wav.scp`` is also accepted; dummy
    transcripts are filled in to satisfy downstream code that expects a ``text``
    column.

    If ``validation_split`` is a fraction in (0, 1) and the requested split
    includes ``train``/``validation``, the data is split accordingly; otherwise
    the full dataset is returned under each requested split name.
    """
    if sample_rate != SAMPLE_RATE:
        print('[WARNING] Sample rate not supported by Whisper')

    def read_kaldi_wav_scp(path):
        utt_to_wav = {}
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    continue
                utt_id, wav_path = parts
                utt_to_wav[utt_id] = _resolve_wav_scp_entry(wav_path)
        return utt_to_wav

    utt_to_wav = read_kaldi_wav_scp(wav_scp_path)

    rows = []
    text_exists = bool(text_path) and Path(text_path).is_file()
    if text_exists:
        utt_to_text = {}
        with open(text_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    continue
                utt_id, text = parts
                utt_to_text[utt_id] = text

        for utt_id, text in utt_to_text.items():
            wav_path = utt_to_wav.get(utt_id)
            if wav_path is None:
                continue
            if text is None or text.strip() == "":
                continue
            rows.append({"utt_id": utt_id, "text": text, "audio": wav_path})
    else:
        # Allow "wav.scp-only" directories by generating dummy transcripts.
        # BEARD pretraining uses only audio features, but downstream code
        # expects a text column.
        print(f"[WARN] Missing text file at {text_path}; using dummy transcripts from wav.scp")
        dummy_text = "DUMMY"
        for utt_id, wav_path in utt_to_wav.items():
            rows.append({"utt_id": utt_id, "text": dummy_text, "audio": wav_path})

    df = pd.DataFrame(rows)
    if debug:
        df = df.head(debug_n)

    ds = Dataset.from_pandas(df)
    ds = ds.cast_column("audio", Audio(sampling_rate=sample_rate))

    if isinstance(split, str):
        split = [split]

    dataset = DatasetDict()
    if validation_split and ("train" in split or "validation" in split):
        if not 0.0 < validation_split < 1.0:
            raise ValueError("validation_split must be between 0 and 1")
        split_ds = ds.train_test_split(test_size=validation_split, seed=seed)
        dataset["train"] = split_ds["train"]
        dataset["validation"] = split_ds["test"]
        if "train" not in split:
            del dataset["train"]
        if "validation" not in split:
            del dataset["validation"]
    else:
        for s in split:
            dataset[s] = ds

    return dataset


def segment_generator_from_file(row, sample_rate):
    """Yield a single example for one segment described by a metadata row.

    ``row`` must contain ``wav`` (path), ``start`` (seconds) and ``duration``
    (seconds). Unreadable segments are skipped silently.
    """
    wav_path = row['wav']
    start = row['start']
    dur = row['duration']
    offset = int(start * sample_rate)
    n_frames = int(dur * sample_rate)
    try:
        audio, sr = sf.read(wav_path,
                            start=offset,
                            frames=n_frames,
                            dtype="float32")
    except RuntimeError:
        return

    yield {
        "audio": {
            "array": audio,
            "sampling_rate": sr,
            "path": wav_path,
        }
    }


def load_segment_datasets_streaming(data_dir: str,
                                    train_metadata_path: str,
                                    dev_metadata_path: str,
                                    sample_rate: int = SAMPLE_RATE):
    """Build streaming train/dev datasets, already sharded for the calling GPU.

    Each metadata CSV must have ``wav``, ``start`` and ``duration`` columns.
    When running under ``torch.distributed``, rows are sharded across ranks so
    each GPU streams a disjoint subset.
    """
    train_files = pd.read_csv(train_metadata_path)
    dev_files = pd.read_csv(dev_metadata_path)

    assert len(train_files) > 0, "No files in train metadata"
    assert len(dev_files) > 0, "No files in dev metadata"

    if dist.is_initialized():
        rank, world = dist.get_rank(), dist.get_world_size()
        train_files = train_files.iloc[rank::world]
        dev_files = dev_files.iloc[rank::world]

        print(f"[Rank {rank}] got {len(train_files)} train files", flush=True)
        print(f"[Rank {rank}] got {len(dev_files)} dev files", flush=True)

    def train_example_generator():
        for _, row in train_files.iterrows():
            yield from segment_generator_from_file(row, sample_rate)

    def dev_example_generator():
        for _, row in dev_files.iterrows():
            yield from segment_generator_from_file(row, sample_rate)

    features = Features({"audio": Audio(sampling_rate=sample_rate)})

    return (
        Dataset.from_generator(train_example_generator,
                               features=features,
                               streaming=True),
        Dataset.from_generator(dev_example_generator,
                               features=features,
                               streaming=True),
    )
