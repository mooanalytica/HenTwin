"""
HenTwin — Acoustic KPI Extraction Script (6 KPIs)
===================================================
scipy + numpy + openpyxl only. Python 3.13 compatible. No librosa needed.

KPIs computed:
    1. Energy Entropy (EE)        — temporal energy irregularity (nats)
                                    METHOD: identical to original script
    2. Spectral Centroid (SC)     — frequency centre of mass (Hz)
                                    METHOD: identical to original script
    3. Band Energy Ratio (BER)    — energy in 2–5 kHz distress band (%)
                                    METHOD: identical to original script
    4. Spectral Flatness (SF)     — tonal vs noise balance [0–1]
                                    METHOD: STFT-based (new)
    5. RMS Energy (dB)            — overall flock arousal level
                                    METHOD: frame-based RMS (new)
    6. Zero Crossing Rate (ZCR)   — vocal activity proxy (conditional)
                                    METHOD: frame-based (new)

OUTPUT Excel file (same structure as original):
    Sheet 1 — clip_level_results   one row per WAV clip, all 6 KPIs
    Sheet 2 — weekly_summary       one row per week: Mean, Min, Max, Std Dev

HOW TO RUN:
    1. Edit ROOM1_FOLDER, ROOM5_FOLDER, OUTPUT_FILE in SETTINGS below
    2. Open Terminal
    3. python3 compute_acoustic_kpis.py
"""

import os
import re
import wave
import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import entropy as scipy_entropy
from scipy.fftpack import dct
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ==============================================================================
# SETTINGS — Edit these before running
# ==============================================================================

ROOM1_FOLDER = "audio/room1/"
ROOM5_FOLDER = "audio/room5/"

# One Excel file will be created per room
OUTPUT_FILE_R1 = "acoustic_kpis_room1.xlsx"
OUTPUT_FILE_R5 = "acoustic_kpis_room5.xlsx"

# Also save CSV versions for the Jupyter notebook
CSV_FILE_R1 = "acoustic_kpis_room1.csv"
CSV_FILE_R5 = "acoustic_kpis_room5.csv"

# Frame parameters — identical to original script
FRAME_DURATION_S      = 0.025   # 25 ms window
HOP_DURATION_S        = 0.010   # 10 ms hop
DISTRESS_BAND_LOW_HZ  = 2000
DISTRESS_BAND_HIGH_HZ = 5000

# ==============================================================================
# EXCEL STYLE COLOURS
# ==============================================================================

COL_DARK_BLUE   = "1F4E79"
COL_LIGHT_BLUE  = "D6E4F0"
COL_WHITE       = "FFFFFF"
COL_DARK_GREEN  = "375623"
COL_LIGHT_GREEN = "E2EFDA"

# ==============================================================================
# SECTION 1 — LOAD WAV
# Identical to original script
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


# ==============================================================================
# SECTION 2 — KPI FUNCTIONS
# ==============================================================================

def compute_energy_entropy(samples, sr):
    """
    EE — Energy Entropy (nats)
    Measures temporal irregularity of energy distribution across 25ms frames.
    IDENTICAL METHOD to original hentwin_acoustic_kpi_extractor.py
    """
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


def compute_spectral_centroid(samples, sr):
    """
    SC — Spectral Centroid (Hz)
    Frequency-weighted centre of mass using Welch PSD.
    IDENTICAL METHOD to original hentwin_acoustic_kpi_extractor.py
    """
    frame_len = int(FRAME_DURATION_S * sr)
    hop_len   = int(HOP_DURATION_S   * sr)

    freqs, psd = signal.welch(
        samples, sr,
        nperseg  = frame_len,
        noverlap = frame_len - hop_len
    )

    psd_sum = psd.sum()
    if psd_sum < 1e-12:
        return 0.0
    return float(np.sum(freqs * psd) / psd_sum)


def compute_band_energy_ratio(samples, sr):
    """
    BER — Band Energy Ratio 2–5 kHz (%)
    Energy fraction in distress band using Welch PSD.
    IDENTICAL METHOD to original hentwin_acoustic_kpi_extractor.py
    """
    frame_len = int(FRAME_DURATION_S * sr)
    hop_len   = int(HOP_DURATION_S   * sr)

    freqs, psd = signal.welch(
        samples, sr,
        nperseg  = frame_len,
        noverlap = frame_len - hop_len
    )

    total = psd.sum()
    if total < 1e-12:
        return 0.0

    band_mask = (freqs >= DISTRESS_BAND_LOW_HZ) & (freqs < DISTRESS_BAND_HIGH_HZ)
    return float(100.0 * psd[band_mask].sum() / total)


def compute_spectral_flatness(samples, sr, n_fft=2048, hop=512):
    """
    SF — Spectral Flatness (Wiener Entropy) [0–1]
    Ratio of geometric to arithmetic mean of power spectrum.
    0 = pure tone (calm), 1 = white noise (stressed).
    Reference: Pereira et al. (2023); Fontana et al. (2017)
    """
    _, _, Zxx  = signal.stft(samples, fs=sr, nperseg=n_fft,
                              noverlap=n_fft - hop, window="hann")
    power      = np.abs(Zxx) ** 2 + 1e-10
    geo_mean   = np.exp(np.mean(np.log(power), axis=0))
    arith_mean = np.mean(power, axis=0)
    return float(np.mean(geo_mean / (arith_mean + 1e-10)))


def compute_rms_db(samples, frame_length=2048, hop=512):
    """
    RMS — RMS Energy (dB)
    Overall flock arousal / sound pressure level.
    Reference: Fontana et al. (2017) Poult. Sci. 96(11):3938-3943
    """
    rms_frames = []
    for start in range(0, len(samples) - frame_length, hop):
        frame = samples[start:start + frame_length]
        rms_frames.append(np.sqrt(np.mean(frame ** 2) + 1e-10))
    if not rms_frames:
        return -60.0
    rms_arr = np.array(rms_frames)
    ref     = np.max(rms_arr) + 1e-10
    return float(np.mean(20 * np.log10(rms_arr / ref + 1e-10)))


def compute_zcr(samples, frame_length=2048, hop=512):
    """
    ZCR — Zero Crossing Rate (crossings/sample)
    Vocal activity proxy — high ZCR indicates irregular/noisy vocalisation.
    Reference: Herborn et al. (2020); de Carvalho Soster et al. (2025)
    NOTE: Interpret with caution in farm environments with equipment noise.
    """
    zcr_frames = []
    for start in range(0, len(samples) - frame_length, hop):
        frame = samples[start:start + frame_length]
        zcr_frames.append(
            np.sum(np.abs(np.diff(np.sign(frame)))) / 2 / frame_length
        )
    return float(np.mean(zcr_frames)) if zcr_frames else 0.0


# ==============================================================================
# SECTION 3 — PROCESS ONE CLIP → ALL 6 KPIs
# ==============================================================================

def process_clip(filepath, room_id, week_num):
    """
    Compute all 6 KPIs for a single WAV clip.
    Returns a result dict with status and all KPI values.
    """
    result = {
        "room_id"       : room_id,
        "week"          : week_num,
        "clip_filename" : os.path.basename(filepath),
        "duration_s"    : None,
        "sample_rate_hz": None,
        "EE"            : None,
        "SC"            : None,
        "BER"           : None,
        "SF"            : None,
        "RMS"           : None,
        "ZCR"           : None,
        "status"        : "ok",
        "error"         : "",
    }

    try:
        samples, sr = load_wav_mono(filepath)
        result["duration_s"]     = round(len(samples) / sr, 3)
        result["sample_rate_hz"] = sr
        result["EE"]             = round(compute_energy_entropy(samples, sr),    6)
        result["SC"]             = round(compute_spectral_centroid(samples, sr),  2)
        result["BER"]            = round(compute_band_energy_ratio(samples, sr),  4)
        result["SF"]             = round(compute_spectral_flatness(samples, sr),  6)
        result["RMS"]            = round(compute_rms_db(samples),                 4)
        result["ZCR"]            = round(compute_zcr(samples),                    6)
    except Exception as e:
        result["status"] = "error"
        result["error"]  = str(e)

    return result


# ==============================================================================
# SECTION 4 — PROCESS ONE ROOM (all weeks, all clips)
# ==============================================================================

def process_room(room_dir, room_id):
    print(f"\n{'='*62}")
    print(f"  Processing {room_id}")
    print(f"  Folder: {room_dir}")
    print(f"{'='*62}")

    if not os.path.exists(room_dir):
        print(f"\n  ERROR: Folder not found -> {room_dir}")
        return None, None

    # Discover Week_X subfolders
    week_folders = []
    for name in os.listdir(room_dir):
        m = re.search(r"[Ww]eek[_\-]?([0-9]+)", name)
        if m and os.path.isdir(os.path.join(room_dir, name)):
            week_folders.append((int(m.group(1)), name))
    week_folders = sorted(week_folders, key=lambda x: x[0])

    if not week_folders:
        print(f"\n  ERROR: No Week_X subfolders found.")
        return None, None

    print(f"\n  Found {len(week_folders)} week folders\n")

    all_clip_results = []

    for week_num, folder_name in week_folders:
        folder_path = os.path.join(room_dir, folder_name)
        wav_files   = sorted([f for f in os.listdir(folder_path)
                               if f.lower().endswith(".wav")])

        if not wav_files:
            print(f"  W{week_num:02d}  {folder_name:<28}  0 clips — skipped")
            continue

        print(f"  W{week_num:02d}  {folder_name:<28}  "
              f"{len(wav_files)} clips ... ", end="")

        week_results = []
        for wav_name in wav_files:
            r = process_clip(
                os.path.join(folder_path, wav_name),
                room_id, week_num
            )
            week_results.append(r)
            all_clip_results.append(r)

        ok     = sum(1 for r in week_results if r["status"] == "ok")
        failed = len(week_results) - ok
        msg    = f"done ({ok} ok"
        if failed:
            msg += f", {failed} failed"
        print(msg + ")")

    if not all_clip_results:
        print(f"\n  No clips processed.")
        return None, None

    # ── Build weekly summary ──────────────────────────────────────────────────
    clip_df = pd.DataFrame(all_clip_results)
    kpi_cols = ["EE","SC","BER","SF","RMS","ZCR"]

    weekly_rows = []
    for week_num in sorted(clip_df["week"].unique()):
        wdf   = clip_df[(clip_df["week"] == week_num) &
                        (clip_df["status"] == "ok")]
        n     = len(wdf)
        if n == 0:
            continue
        row = {"week": week_num, "n_clips": n}
        for kpi in kpi_cols:
            vals = wdf[kpi].dropna()
            row[f"{kpi}_mean"] = round(float(vals.mean()), 6) if len(vals) else None
            row[f"{kpi}_min"]  = round(float(vals.min()),  6) if len(vals) else None
            row[f"{kpi}_max"]  = round(float(vals.max()),  6) if len(vals) else None
            row[f"{kpi}_std"]  = round(float(vals.std()),  6) if len(vals) else None
        weekly_rows.append(row)

    weekly_df = pd.DataFrame(weekly_rows)

    print(f"\n  Weekly summary ({room_id}):\n")
    display_cols = ["week","n_clips"] + [f"{k}_mean" for k in kpi_cols]
    print(weekly_df[display_cols].to_string(index=False))

    return clip_df, weekly_df


# ==============================================================================
# SECTION 5 — WRITE EXCEL OUTPUT
# Same visual structure as original, extended to 6 KPIs
# ==============================================================================

def write_excel(clip_df, weekly_df, output_path, room_id):
    wb = Workbook()

    thin = Border(
        left   = Side(style="thin", color="AAAAAA"),
        right  = Side(style="thin", color="AAAAAA"),
        top    = Side(style="thin", color="AAAAAA"),
        bottom = Side(style="thin", color="AAAAAA"),
    )

    def hdr(cell, bg=COL_DARK_BLUE, fc=COL_WHITE):
        cell.font      = Font(bold=True, color=fc, name="Arial", size=10)
        cell.fill      = PatternFill("solid", fgColor=bg)
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
        cell.border    = thin

    def dat(cell, row_idx, align="center"):
        bg = COL_LIGHT_BLUE if row_idx % 2 == 0 else COL_WHITE
        cell.fill      = PatternFill("solid", fgColor=bg)
        cell.alignment = Alignment(horizontal=align, vertical="center")
        cell.border    = thin
        cell.font      = Font(name="Arial", size=10)

    # ── SHEET 1 — Clip-level results ──────────────────────────────────────────
    ws1          = wb.active
    ws1.title    = "clip_level_results"
    clip_headers = [
        "Room ID", "Week", "Clip Filename",
        "Duration (s)", "Sample Rate (Hz)",
        "Energy Entropy\n(nats)",
        "Spectral Centroid\n(Hz)",
        "Band Energy Ratio\n2–5 kHz (%)",
        "Spectral Flatness\n[0–1]",
        "RMS Energy\n(dB)",
        "Zero Crossing\nRate",
        "Status", "Error",
    ]
    clip_fields = [
        "room_id","week","clip_filename","duration_s","sample_rate_hz",
        "EE","SC","BER","SF","RMS","ZCR","status","error",
    ]

    ws1.row_dimensions[1].height = 42
    for ci, h in enumerate(clip_headers, 1):
        hdr(ws1.cell(row=1, column=ci, value=h))

    for ri, rec in enumerate(clip_df.to_dict("records"), 2):
        for ci, field in enumerate(clip_fields, 1):
            val   = rec.get(field, "")
            cell  = ws1.cell(row=ri, column=ci, value=val)
            align = "left" if field in ("clip_filename","room_id","error") else "center"
            dat(cell, ri, align)

    for i, w in enumerate(
        [12, 7, 35, 12, 16, 18, 18, 20, 16, 14, 14, 10, 30], 1
    ):
        ws1.column_dimensions[get_column_letter(i)].width = w
    ws1.freeze_panes = "A2"

    # ── SHEET 2 — Weekly summary ──────────────────────────────────────────────
    ws2       = wb.create_sheet("weekly_summary")
    kpi_cols  = ["EE","SC","BER","SF","RMS","ZCR"]
    kpi_units = {
        "EE" : "Energy Entropy (nats)",
        "SC" : "Spectral Centroid (Hz)",
        "BER": "Band Energy Ratio 2–5kHz (%)",
        "SF" : "Spectral Flatness [0–1]",
        "RMS": "RMS Energy (dB)",
        "ZCR": "Zero Crossing Rate",
    }

    # Metadata block
    meta = [
        [f"HenTwin Acoustic KPI — Weekly Summary"],
        [f"Room: {room_id}"],
        [f"KPIs: EE | SC | BER | SF | RMS | ZCR"],
        [f"EE/SC/BER: method identical to original extractor script"],
        [""],
    ]
    for row in meta:
        ws2.append(row)
    ws2["A1"].font = Font(bold=True, name="Arial", size=12, color=COL_DARK_BLUE)
    ws2["A2"].font = Font(bold=True, name="Arial", size=10)
    ws2["A3"].font = Font(italic=True, name="Arial", size=10)
    ws2["A4"].font = Font(italic=True, name="Arial", size=9, color="888888")

    # Group header row (row 6)
    # Columns: Week | N | EE×4 | SC×4 | BER×4 | SF×4 | RMS×4 | ZCR×4
    group_defs = [("", 1, 2)] + [
        (kpi_units[k], 3 + i*4, 3 + i*4 + 3)
        for i, k in enumerate(kpi_cols)
    ]
    ws2.row_dimensions[6].height = 30
    for label, sc, ec in group_defs:
        if sc != ec:
            ws2.merge_cells(
                start_row=6, start_column=sc,
                end_row=6,   end_column=ec
            )
        bg = COL_DARK_GREEN if label else COL_DARK_BLUE
        hdr(ws2.cell(row=6, column=sc, value=label), bg=bg)

    # Sub-header row (row 7)
    sub_headers = ["Week", "N Clips"]
    for _ in kpi_cols:
        sub_headers += ["Mean", "Min", "Max", "Std Dev"]
    ws2.row_dimensions[7].height = 28
    for ci, h in enumerate(sub_headers, 1):
        hdr(ws2.cell(row=7, column=ci, value=h))

    # Data rows (from row 8)
    weekly_fields = ["week", "n_clips"]
    for k in kpi_cols:
        weekly_fields += [f"{k}_mean", f"{k}_min", f"{k}_max", f"{k}_std"]

    for ri, rec in enumerate(weekly_df.to_dict("records"), 8):
        for ci, field in enumerate(weekly_fields, 1):
            val  = rec.get(field, "")
            cell = ws2.cell(row=ri, column=ci, value=val)
            dat(cell, ri)

    # Column widths for sheet 2
    ws2.column_dimensions["A"].width = 8
    ws2.column_dimensions["B"].width = 9
    for i in range(3, 3 + len(kpi_cols)*4):
        ws2.column_dimensions[get_column_letter(i)].width = 14

    ws2.freeze_panes = "A8"

    wb.save(output_path)
    print(f"\n  Excel saved -> {output_path}")


# ==============================================================================
# SECTION 6 — MAIN
# ==============================================================================

if __name__ == "__main__":

    print("\n" + "="*62)
    print("  HenTwin — Acoustic KPI Extraction (6 KPIs)")
    print("  EE / SC / BER : identical method to original script")
    print("  SF / RMS / ZCR: new KPIs")
    print("  scipy + numpy + openpyxl | Python 3.13 compatible")
    print("="*62)

    rooms = [
        ("Room_1", ROOM1_FOLDER, OUTPUT_FILE_R1, CSV_FILE_R1),
        ("Room_5", ROOM5_FOLDER, OUTPUT_FILE_R5, CSV_FILE_R5),
    ]

    for room_id, folder, xlsx_out, csv_out in rooms:

        clip_df, weekly_df = process_room(folder, room_id)

        if clip_df is None:
            print(f"\n  {room_id} — skipped due to errors above.\n")
            continue

        # Save Excel (clip-level + weekly summary)
        write_excel(clip_df, weekly_df, xlsx_out, room_id)

        # Save CSV of weekly summary for Jupyter notebook
        csv_cols = ["week","EE_mean","SC_mean","BER_mean",
                    "SF_mean","RMS_mean","ZCR_mean"]
        csv_df = weekly_df[csv_cols].copy()
        csv_df.columns = ["Week","EE","SC","BER","SF","RMS","ZCR"]
        csv_df.to_csv(csv_out, index=False)
        print(f"  CSV saved  -> {csv_out}")

    print("\n" + "="*62)
    print("  EXTRACTION COMPLETE")
    print(f"  Room 1 Excel -> {OUTPUT_FILE_R1}")
    print(f"  Room 5 Excel -> {OUTPUT_FILE_R5}")
    print(f"  Room 1 CSV   -> {CSV_FILE_R1}")
    print(f"  Room 5 CSV   -> {CSV_FILE_R5}")
    print("="*62 + "\n")
