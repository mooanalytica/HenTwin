"""
HenTwin — Fixed-duration energy entropy (Prof. item 2)
=====================================================
Recomputes energy entropy (EE) on standardized fixed-duration audio segments, so that
every EE value is computed over the same number of 25 ms frames and recording length
cannot influence it.

Method:
  * Each WAV clip is divided into consecutive, non-overlapping segments of SEGMENT_S
    seconds, starting at the beginning of the clip; a final partial segment is discarded.
  * EE is computed on each segment with the SAME function as compute_acoustic_kpis.py
    (25 ms frames, 10 ms hop, entropy of frame-RMS distribution, in nats).
  * Clip value = mean EE of its segments. Weekly value = mean of clip values
    (same aggregation as the existing KPI pipeline).
  * Because every segment has the same number of frames N, EE_fixed / ln(N) is also
    reported on the same 0–1 scale as the length-normalized EE used in the paper.

SEGMENT_S = 9.0 s is just below the shortest clip in the dataset (9.5 s), so every clip
contributes at least one segment.

HOW TO RUN:
  1. Check ROOM1_FOLDER, ROOM5_FOLDER and OUT_DIR below (same folders as compute_acoustic_kpis.py)
  2. python3 compute_EE_fixed_duration.py
OUTPUT (in OUT_DIR):
  EE_fixed_duration_room1.csv, EE_fixed_duration_room5.csv   (one row per clip)
"""

import os
import re
import wave
import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy

# ==============================================================================
# SETTINGS
# ==============================================================================
ROOM1_FOLDER = "audio/room1/"
ROOM5_FOLDER = "audio/room5/"
OUT_DIR      = "."

SEGMENT_S        = 9.0     # fixed segment duration (s)
FRAME_DURATION_S = 0.025   # 25 ms window  — identical to compute_acoustic_kpis.py
HOP_DURATION_S   = 0.010   # 10 ms hop     — identical to compute_acoustic_kpis.py

# ==============================================================================
# Identical to compute_acoustic_kpis.py
# ==============================================================================
def load_wav_mono(filepath):
    with wave.open(filepath, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth  = wf.getsampwidth()
        framerate  = wf.getframerate()
        n_frames   = wf.getnframes()
        raw_bytes  = wf.readframes(n_frames)

    dtype_map = {1: np.int8, 2: np.int16, 4: np.int32}
    if sampwidth not in dtype_map:
        raise ValueError(f"Unsupported sample width: {sampwidth} bytes")

    dtype   = dtype_map[sampwidth]
    samples = np.frombuffer(raw_bytes, dtype=dtype).astype(np.float64)

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    max_val = float(np.iinfo(dtype).max)
    samples = samples / max_val

    return samples, int(framerate)


def compute_energy_entropy(samples, sr):
    frame_len = int(FRAME_DURATION_S * sr)
    hop_len   = int(HOP_DURATION_S   * sr)
    n_frames  = 1 + (len(samples) - frame_len) // hop_len

    rms_frames = np.array([
        np.sqrt(np.mean(
            samples[i * hop_len: i * hop_len + frame_len] ** 2
        ))
        for i in range(n_frames)
    ])

    rms_norm = rms_frames / (rms_frames.sum() + 1e-10)
    return float(scipy_entropy(rms_norm + 1e-10))

# ==============================================================================
# Fixed-duration processing
# ==============================================================================
def process_clip_fixed(filepath, room_id, week_num):
    rec = {"room_id": room_id, "week": week_num, "clip_filename": os.path.basename(filepath),
           "duration_s": None, "sample_rate_hz": None, "n_segments": 0,
           "frames_per_segment": None, "EE_fixed_nats": None, "EE_fixed_norm": None,
           "EE_fixed_seg_sd": None, "status": "ok", "error": ""}
    try:
        samples, sr = load_wav_mono(filepath)
        rec["duration_s"]     = round(len(samples) / sr, 3)
        rec["sample_rate_hz"] = sr
        seg_len = int(round(SEGMENT_S * sr))
        n_seg   = len(samples) // seg_len
        if n_seg == 0:
            raise ValueError(f"clip shorter than {SEGMENT_S} s")
        frame_len = int(FRAME_DURATION_S * sr)
        hop_len   = int(HOP_DURATION_S * sr)
        n_frames  = 1 + (seg_len - frame_len) // hop_len
        ee = [compute_energy_entropy(samples[k*seg_len:(k+1)*seg_len], sr) for k in range(n_seg)]
        rec["n_segments"]         = n_seg
        rec["frames_per_segment"] = n_frames
        rec["EE_fixed_nats"]      = round(float(np.mean(ee)), 6)
        rec["EE_fixed_norm"]      = round(float(np.mean(ee)) / np.log(n_frames), 6)
        rec["EE_fixed_seg_sd"]    = round(float(np.std(ee, ddof=1)), 6) if n_seg > 1 else 0.0
    except Exception as e:
        rec["status"] = "error"
        rec["error"]  = str(e)
    return rec


def process_room(room_dir, room_id):
    print(f"\n{room_id}: {room_dir}")
    if not os.path.exists(room_dir):
        print("  ERROR: folder not found"); return None
    week_folders = []
    for name in os.listdir(room_dir):
        m = re.search(r"[Ww]eek[_\-]?([0-9]+)", name)
        if m and os.path.isdir(os.path.join(room_dir, name)):
            week_folders.append((int(m.group(1)), name))
    rows = []
    for week_num, folder_name in sorted(week_folders):
        folder_path = os.path.join(room_dir, folder_name)
        wavs = sorted(f for f in os.listdir(folder_path) if f.lower().endswith(".wav"))
        for w in wavs:
            rows.append(process_clip_fixed(os.path.join(folder_path, w), room_id, week_num))
        print(f"  W{week_num:02d}: {len(wavs)} clips")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(f"Fixed-duration EE: segment = {SEGMENT_S} s, frame = 25 ms, hop = 10 ms")
    for room_id, folder, fname in [("Room_1", ROOM1_FOLDER, "EE_fixed_duration_room1.csv"),
                                   ("Room_5", ROOM5_FOLDER, "EE_fixed_duration_room5.csv")]:
        df = process_room(folder, room_id)
        if df is None or df.empty:
            continue
        out = os.path.join(OUT_DIR, fname)
        df.to_csv(out, index=False)
        ok = df[df["status"] == "ok"]
        print(f"  {len(ok)} clips ok, {int((df['status'] != 'ok').sum())} errors; "
              f"segments per clip {ok['n_segments'].min()}–{ok['n_segments'].max()}; "
              f"frames per segment {ok['frames_per_segment'].unique().tolist()}")
        print(f"  saved -> {out}")
