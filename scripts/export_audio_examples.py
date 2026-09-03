"""
Export one representative, playable audio clip per class (quiet, breathe, snore)
for the README's Dataset section. Reads raw waveforms from the local HuggingFace
DreamCatcher cache (no re-download if already prepared).
"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from src.data.dreamcatcher_dataset import CLASS_LABELS, ORIGINAL_INDICES
from src.data.dreamcatcher_hf import DreamCatcherHFAudioConfig, DreamCatcherHFAudioDataset

OUTPUT_DIR = Path("docs/audio")
SPLIT = "train"
POOL_SIZE = 100
CLIP_SECONDS = 4.0
SEED = 42
NORMALIZE_PEAK = 0.9  # earable mic recordings are naturally quiet; normalize for audibility

# Selection strategy per class:
# - "quiet" should sound like typical ambient background, not a fluke -> pick near-median RMS.
# - "breathe"/"snore" should contain a clearly audible event -> pick highest RMS available.
SELECTION_MODE = {"quiet": "median", "breathe": "max", "snore": "max"}


def load_valid_pool_clips(ds, labels_arr, orig_label: int, sample_rate: int, rng: np.random.Generator):
    """Load waveforms + RMS/crest-factor stats for a random candidate pool of one class."""
    candidates = np.where(labels_arr == orig_label)[0]
    pool = rng.choice(candidates, size=min(POOL_SIZE, len(candidates)), replace=False)

    clips = []  # list of (idx, y, rms, crest_factor)
    for idx in pool:
        row = ds.ds[int(idx)]
        audio = row.get("audio") or row.get("audio_data")
        y = np.asarray(audio["array"], dtype=np.float32)
        if y.ndim == 2:
            y = y.mean(axis=0)
        if y.size < sample_rate // 2 or not np.isfinite(y).all():
            continue
        rms = float(np.sqrt(np.mean(y**2)))
        peak = float(np.max(np.abs(y)))
        crest = peak / rms if rms > 0 else 0.0
        clips.append((int(idx), y, rms, crest))

    if not clips:
        raise RuntimeError(f"No valid clip found for original label {orig_label}")
    return clips


def pick_representative_clip(clips, mode: str):
    rms_values = np.array([c[2] for c in clips])
    if mode == "max":
        pick = clips[int(np.argmax(rms_values))]
    elif mode == "median":
        median_rms = float(np.median(rms_values))
        pick = min(clips, key=lambda c: abs(c[2] - median_rms))
    else:
        raise ValueError(f"Unknown selection mode: {mode}")
    idx, y, rms, crest = pick
    return idx, y, rms, crest


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = DreamCatcherHFAudioConfig(sample_rate=16000, n_mels=64, clip_seconds=5.0)
    ds = DreamCatcherHFAudioDataset(
        split=SPLIT,
        cfg=cfg,
        dataset_mode="full",
        run_name="export_audio_examples",
        steps_csv="results/run_steps.csv",
    )
    label_col = "label" if "label" in ds.ds.column_names else "event_label"
    labels_arr = np.asarray(ds.ds[label_col])

    rng = np.random.default_rng(SEED)
    target_len = int(cfg.sample_rate * CLIP_SECONDS)

    picked = {}  # class_name -> (idx, y, rms, crest)
    for class_name, orig_id in zip(CLASS_LABELS, ORIGINAL_INDICES):
        clips = load_valid_pool_clips(ds, labels_arr, orig_id, cfg.sample_rate, rng)
        idx, y, rms, crest = pick_representative_clip(clips, SELECTION_MODE[class_name])
        if y.shape[0] > target_len:
            y = y[:target_len]
        picked[class_name] = (idx, y, rms, crest)

    # Apply one shared gain across all three clips so relative loudness between
    # classes (e.g. "quiet" being much quieter than "snore") is preserved.
    shared_peak = max(float(np.max(np.abs(y))) for _, y, _, _ in picked.values())
    gain = (NORMALIZE_PEAK / shared_peak) if shared_peak > 0 else 1.0

    manifest = {
        "split": SPLIT,
        "sample_rate": cfg.sample_rate,
        "clip_seconds": CLIP_SECONDS,
        "shared_gain": gain,
        "examples": {},
    }

    for class_name, (idx, y, rms, crest) in picked.items():
        y_out = y * gain
        out_path = OUTPUT_DIR / f"{class_name}.wav"
        sf.write(out_path, y_out, cfg.sample_rate)
        manifest["examples"][class_name] = {
            "source_index": idx,
            "file": out_path.name,
            "duration_s": round(y.shape[0] / cfg.sample_rate, 2),
            "raw_rms": round(rms, 6),
            "crest_factor": round(crest, 2),
        }
        print(
            f"Saved {out_path} (source_index={idx}, duration={y.shape[0] / cfg.sample_rate:.2f}s, "
            f"raw_rms={rms:.4f}, crest={crest:.2f})"
        )

    with open(OUTPUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote manifest: {OUTPUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
