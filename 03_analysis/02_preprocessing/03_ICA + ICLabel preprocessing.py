"""ICA + ICLabel preprocessing for the Dortmund eyes-closed EEG.

Agreed pipeline (Fred, Nov 2026):

    1.  Load EDF, drop "Status", set montage
    2.  Restore missing channels + merge saved bads
    3.  Resample to 500 Hz
    4.  Notch 50 + 100 Hz
    5.  ICA copy: 1-100 Hz, average ref
    6.  Analysis copy: 1-40 Hz, average ref
    7.  Fit extended-infomax ICA
    8.  ICLabel, exclude artefact components
    9.  Apply ICA to analysis copy
    10. Interpolate bads
    11. Common average reference
    12. Save data, ICA, log, report

Input files are read-only.

Needs: uv add mne-icalabel onnxruntime
"""

import glob
import json
import os

import matplotlib

# No on-screen figures.
matplotlib.use("Agg")

import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA
from mne_icalabel import label_components

from src.config import BASE_DIR_DORT, DIR_PREPDATA, DIR_PROJ, DORTMUND_ANNOTATIONS_DIR


# ---------------------------------------------------------------------------
# PATHS  -  switch USE_TEST_DATA to False for the real Dortmund data
# ---------------------------------------------------------------------------

USE_TEST_DATA = True

if USE_TEST_DATA:
    # Test EDFs from "Sub Files/Remove Channels - Bad Marks.py".
    TEST_DIR = DIR_PROJ / "zRandom Files for Checking.local"
    edf_files = sorted(glob.glob(str(TEST_DIR / "*_test.edf")))
    channels_tsv_dir = TEST_DIR / "Originals"
    # Deliberately removed channels, to verify step 2.
    REMOVED_CHANNELS_CSV = TEST_DIR / "removed_channels.csv"
    OUTPUT_DIR = TEST_DIR / "After ICA"
else:
    edf_files = sorted(glob.glob(
        os.path.join(BASE_DIR_DORT, "sub-*", "**", "eeg", "*task-EyesClosed*_eeg.edf"),
        recursive=True,
    ))
    channels_tsv_dir = BASE_DIR_DORT
    REMOVED_CHANNELS_CSV = None
    OUTPUT_DIR = DIR_PREPDATA / "03_dortmund_ica_iclabel"

# Skip macOS "._" metadata files.
edf_files = [f for f in edf_files if not os.path.basename(f).startswith("._")]
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# PARAMETERS
# ---------------------------------------------------------------------------

# First N files only (None = all).
N_FILES = None

MONTAGE_NAME = "standard_1005"

# Never upsampled.
TARGET_SFREQ = 500.0

# NOTE for Fred: pipeline says 50 Hz only; 100 Hz added because the ICA copy
# is low-passed at 100 Hz and would keep that harmonic.
NOTCH_FREQS = [50, 100]

# ICLabel expects 1-100 Hz, average-referenced data.
ICA_L_FREQ, ICA_H_FREQ = 1.0, 100.0
ANALYSIS_L_FREQ, ANALYSIS_H_FREQ = 1.0, 40.0

# Extended infomax (required by ICLabel); fixed seed for reproducibility.
ICA_METHOD = "infomax"
ICA_FIT_PARAMS = dict(extended=True)
ICA_RANDOM_STATE = 97

# Exclude if top label not in KEEP_LABELS and probability >= THRESHOLD.
THRESHOLD = 0.8
KEEP_LABELS = ("brain", "other")

# Detail plots are slow. False = details for excluded components only.
REPORT_ALL_COMPONENTS = False


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def load_annotations_csv(annotation_file, raw):
    # As in 00_annotate_dortmund_data.py: timestamp onsets -> seconds.
    df = pd.read_csv(annotation_file)
    meas_date = raw.info["meas_date"]
    if df.empty:
        return mne.Annotations([], [], [], orig_time=meas_date)
    try:
        onset = df["onset"].astype(float).to_numpy()
    except ValueError:
        reference = (
            pd.Timestamp(meas_date).tz_convert(None)
            if meas_date is not None
            else pd.Timestamp("1970-01-01")
        )
        onset = (pd.to_datetime(df["onset"]) - reference).dt.total_seconds().to_numpy()
    return mne.Annotations(
        onset=onset,
        duration=df["duration"].to_numpy(),
        description=df["description"].astype(str).to_numpy(),
        orig_time=meas_date,
    )


def is_bad(description):
    # MNE rule: "bad*" (any case) is bad.
    return description.lower().startswith("bad")


def ok(passed):
    return "OK" if passed else "FAIL"


# ---------------------------------------------------------------------------
# REFERENCE CHANNEL LIST AND TEST INFO
# ---------------------------------------------------------------------------

# Full 64-channel list from a BIDS channels.tsv.
channels_tsv = sorted(
    f for f in glob.glob(os.path.join(channels_tsv_dir, "**", "*_channels.tsv"), recursive=True)
    if not os.path.basename(f).startswith("._")
)[0]
channels_df = pd.read_csv(channels_tsv, sep="\t")
FULL_CHANNELS = channels_df.loc[channels_df["type"] == "EEG", "name"].tolist()
print(f"Reference channel list: {len(FULL_CHANNELS)} EEG channels from {channels_tsv}")

removed_channels = {}
if REMOVED_CHANNELS_CSV is not None:
    removed_df = pd.read_csv(REMOVED_CHANNELS_CSV)
    removed_channels = {
        row["file"]: set(row["removed_channels"].split(";"))
        for _, row in removed_df.iterrows()
    }

if N_FILES is not None:
    edf_files = edf_files[:N_FILES]
print(f"Processing {len(edf_files)} file(s). Output: {OUTPUT_DIR}")
if not edf_files:
    raise FileNotFoundError("No EDF files found to process.")

summary_rows = []


# ---------------------------------------------------------------------------
# PROCESS EVERY RECORDING
# ---------------------------------------------------------------------------

for file_path in edf_files:
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    # CSVs use the original name (without "_test").
    original_name = file_name.removesuffix("_test")
    print(f"\n{'=' * 70}\n{file_name}\n{'=' * 70}")

    # --- STEP 1: load, drop Status, set montage ----------------------------
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    if "Status" in raw.ch_names:
        raw.drop_channels(["Status"])
        print("  [1] Dropped 'Status' channel.")

    # Real data: BAD annotations from Gesine's CSV (test EDFs already have them).
    if not USE_TEST_DATA:
        annotation_file = DORTMUND_ANNOTATIONS_DIR / f"{original_name}_annotations.csv"
        if annotation_file.exists():
            raw.set_annotations(raw.annotations + load_annotations_csv(annotation_file, raw))
        else:
            print(f"  [1] WARNING: no annotation CSV found: {annotation_file}")
    raw.set_montage(MONTAGE_NAME, verbose=False)
    print(f"  [1] Loaded {len(raw.ch_names)} channels at {raw.info['sfreq']:g} Hz, montage set.")

    # --- STEP 2: restore missing channels, merge saved bad channels -------
    # Missing channels: added as flat + bad, so they skip ICA and get
    # interpolated. Every recording ends with 64 channels.
    restored = [ch for ch in FULL_CHANNELS if ch not in raw.ch_names]
    if restored:
        flat = mne.io.RawArray(
            np.zeros((len(restored), raw.n_times)),
            mne.create_info(restored, raw.info["sfreq"], "eeg"),
            verbose=False,
        )
        flat.set_meas_date(raw.info["meas_date"])
        raw.add_channels([flat], force_update_info=True)
    raw.reorder_channels(FULL_CHANNELS)

    # Gesine's bad channels. Automated detection pending Fred's decision.
    saved_bads = []
    bad_channels_file = DORTMUND_ANNOTATIONS_DIR / f"{original_name}_bad_channels.csv"
    if bad_channels_file.exists():
        saved_bads = pd.read_csv(bad_channels_file)["channel"].astype(str).tolist()
        saved_bads = [ch for ch in saved_bads if ch in raw.ch_names]

    raw.info["bads"] = list(dict.fromkeys(restored + saved_bads))
    # Again, for restored channel positions.
    raw.set_montage(MONTAGE_NAME, verbose=False)
    print(f"  [2] Restored channels: {restored}")
    print(f"  [2] Saved bad channels: {saved_bads}")
    print(f"  [2] info['bads']: {raw.info['bads']}")

    n_eeg = len(mne.pick_types(raw.info, eeg=True, exclude=[]))
    expected_removed = removed_channels.get(f"{file_name}.edf")
    check_64 = n_eeg == 64
    check_bads = (
        set(raw.info["bads"]) == expected_removed | set(saved_bads)
        if expected_removed is not None else None
    )
    print(
        f"  [2] Check: {n_eeg} EEG channels {ok(check_64)} | bads match "
        f"removed_channels.csv: {'n/a' if check_bads is None else ok(check_bads)}"
    )

    # --- STEP 3: resample (never upsample) ---------------------------------
    # resample() includes anti-alias filtering.
    original_sfreq = raw.info["sfreq"]
    if original_sfreq > TARGET_SFREQ:
        raw.resample(TARGET_SFREQ, verbose=False)
        print(f"  [3] Resampled {original_sfreq:g} -> {TARGET_SFREQ:g} Hz.")
    else:
        print(f"  [3] Kept {original_sfreq:g} Hz (no upsampling).")

    # For the report's "before" PSD.
    raw_before = raw.copy()

    # --- STEP 4: notch filter ----------------------------------------------
    raw.notch_filter(NOTCH_FREQS, verbose=False)
    print(f"  [4] Notch filter at {NOTCH_FREQS} Hz.")

    # --- STEP 5: ICA copy (1-100 Hz + average reference) -------------------
    # Bads are excluded from the average.
    raw_ica = raw.copy().filter(ICA_L_FREQ, ICA_H_FREQ, verbose=False)
    raw_ica.set_eeg_reference("average", verbose=False)
    print(f"  [5] ICA copy: {ICA_L_FREQ:g}-{ICA_H_FREQ:g} Hz, average reference.")

    # --- STEP 6: analysis copy (1-40 Hz + average reference) ---------------
    # Average ref to match the ICA copy, so the ICA applies correctly.
    raw_clean = raw.copy().filter(ANALYSIS_L_FREQ, ANALYSIS_H_FREQ, verbose=False)
    raw_clean.set_eeg_reference("average", verbose=False)
    print(f"  [6] Analysis copy: {ANALYSIS_L_FREQ:g}-{ANALYSIS_H_FREQ:g} Hz, average reference.")

    # --- STEP 7: fit ICA ----------------------------------------------------
    # Good channels only; average ref lowers rank by 1.
    picks = mne.pick_types(raw_ica.info, eeg=True, exclude="bads")
    n_components = len(picks) - 1
    ica = ICA(
        n_components=n_components,
        method=ICA_METHOD,
        fit_params=ICA_FIT_PARAMS,
        random_state=ICA_RANDOM_STATE,
        max_iter="auto",
    )
    # Skip BAD intervals.
    ica.fit(raw_ica, picks=picks, reject_by_annotation=True, verbose=False)

    bad_annotations = [a for a in raw_ica.annotations if is_bad(a["description"])]
    n_bad_intervals = len(bad_annotations)
    bad_duration = float(sum(a["duration"] for a in bad_annotations))
    n_good_samples = raw_ica.get_data(picks=[picks[0]], reject_by_annotation="omit").shape[1]
    check_ica_channels = (
        set(ica.ch_names) == {raw_ica.ch_names[i] for i in picks}
        and not set(ica.ch_names) & set(raw_ica.info["bads"])
    )
    check_ica_skipped = ica.n_samples_ == n_good_samples
    print(
        f"  [7] ICA: {n_components} components on {len(picks)} good channels, "
        f"{ica.n_samples_} of {raw_ica.n_times} samples used "
        f"({n_bad_intervals} BAD intervals, {bad_duration:.1f} s)."
    )
    print(
        f"  [7] Check: fitted only on good channels {ok(check_ica_channels)} | "
        f"BAD intervals skipped {ok(check_ica_skipped)}"
    )

    # --- STEP 8: ICLabel ----------------------------------------------------
    ic_labels = label_components(raw_ica, ica, method="iclabel")
    components = []
    for idx, (label, proba) in enumerate(zip(ic_labels["labels"], ic_labels["y_pred_proba"])):
        exclude = label not in KEEP_LABELS and proba >= THRESHOLD
        if exclude:
            reason = f"top label '{label}' with probability {proba:.2f} >= {THRESHOLD}"
        elif label in KEEP_LABELS:
            reason = f"kept: label '{label}'"
        else:
            reason = f"kept: '{label}' probability {proba:.2f} < {THRESHOLD}"
        components.append({
            "component": idx,
            "label": label,
            "probability": round(float(proba), 4),
            "excluded": bool(exclude),
            "reason": reason,
        })
    ica.exclude = [c["component"] for c in components if c["excluded"]]
    excluded_labels = [c["label"] for c in components if c["excluded"]]
    print(f"  [8] Excluded {len(ica.exclude)} component(s): "
          + ", ".join(f"ICA{c['component']:03d} {c['label']} ({c['probability']:.2f})"
                      for c in components if c["excluded"]))

    # --- STEP 9: apply ICA to the 1-40 Hz copy ------------------------------
    ica.apply(raw_clean, verbose=False)
    print("  [9] ICA applied to the analysis copy.")

    # --- STEP 10: interpolate bad channels ----------------------------------
    interpolated = list(raw_clean.info["bads"])
    raw_clean.interpolate_bads(reset_bads=True, verbose=False)
    print(f"  [10] Interpolated: {interpolated}")

    # --- STEP 11: common average reference ----------------------------------
    # Now includes the interpolated channels.
    # TODO (ask Fred): restore reference FCz as 65th channel with
    # raw_clean.add_reference_channels("FCz")?
    raw_clean.set_eeg_reference("average", verbose=False)
    print("  [11] Common average reference applied.")

    final_n_eeg = len(mne.pick_types(raw_clean.info, eeg=True, exclude=[]))
    final_data = raw_clean.get_data(picks="eeg")
    check_final_64 = final_n_eeg == 64
    check_no_bads = len(raw_clean.info["bads"]) == 0
    # Channel mean must be zero.
    check_avg_ref = bool(np.abs(final_data.mean(axis=0)).max() < 1e-12)
    check_sfreq = raw_clean.info["sfreq"] == TARGET_SFREQ
    print(
        f"  [11] Check: {final_n_eeg} EEG channels {ok(check_final_64)} | "
        f"no bads {ok(check_no_bads)} | average referenced {ok(check_avg_ref)} | "
        f"{raw_clean.info['sfreq']:g} Hz {ok(check_sfreq)}"
    )

    # --- STEP 12: save ------------------------------------------------------
    clean_file = OUTPUT_DIR / f"{file_name}_clean_raw.fif"
    ica_file = OUTPUT_DIR / f"{file_name}_ica.fif"
    log_file = OUTPUT_DIR / f"{file_name}_log.json"
    report_file = OUTPUT_DIR / f"{file_name}_report.html"

    raw_clean.save(clean_file, overwrite=True, verbose=False)
    ica.save(ica_file, overwrite=True, verbose=False)

    log = {
        "input_file": str(file_path),
        "restored_channels": restored,
        "saved_bad_channels": saved_bads,
        "interpolated_channels": interpolated,
        "bad_intervals": {"count": n_bad_intervals, "total_duration_s": round(bad_duration, 3)},
        "ica": {
            "n_components": n_components,
            "fit_channels": ica.ch_names,
            "n_samples_used": int(ica.n_samples_),
            "n_samples_total": int(raw_ica.n_times),
            "excluded_components": ica.exclude,
            "components": components,
        },
        "parameters": {
            "montage": MONTAGE_NAME,
            "original_sfreq": original_sfreq,
            "target_sfreq": TARGET_SFREQ,
            "notch_freqs": NOTCH_FREQS,
            "ica_band": [ICA_L_FREQ, ICA_H_FREQ],
            "analysis_band": [ANALYSIS_L_FREQ, ANALYSIS_H_FREQ],
            "ica_method": ICA_METHOD,
            "ica_fit_params": ICA_FIT_PARAMS,
            "ica_random_state": ICA_RANDOM_STATE,
            "iclabel_threshold": THRESHOLD,
            "iclabel_keep_labels": list(KEEP_LABELS),
        },
    }
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    print("  [12] Building report (this can take a minute)...")
    report = mne.Report(title=file_name, verbose=False)
    report.add_raw(raw_before, title="Before (restored + resampled, unfiltered)",
                   psd=True, butterfly=False)
    report.add_raw(raw_clean, title="After (ICA cleaned, interpolated, average ref)",
                   psd=True, butterfly=False)
    if REPORT_ALL_COMPONENTS:
        report.add_ica(ica, title="ICA components", inst=raw_ica)
    else:
        # Topomaps for all, details for excluded only (needs two calls).
        report.add_ica(ica, title="ICA components (all)", inst=None)
        if ica.exclude:
            report.add_ica(ica, title="Excluded components (details)",
                           inst=raw_ica, picks=ica.exclude)
    table = pd.DataFrame(components).to_html(index=False)
    report.add_html(table, title=f"ICLabel labels (excluded: {ica.exclude})")
    report.save(report_file, overwrite=True, open_browser=False, verbose=False)
    print(f"  [12] Saved: {clean_file.name}, {ica_file.name}, {log_file.name}, {report_file.name}")

    summary_rows.append({
        "file": file_name,
        "64_ch_restored": check_64,
        "bads_match_csv": check_bads,
        "ica_good_ch_only": check_ica_channels,
        "bad_skipped": check_ica_skipped,
        "n_excluded": len(ica.exclude),
        "excluded_labels": ", ".join(excluded_labels),
        "final_64_ch": check_final_64,
        "no_bads": check_no_bads,
        "avg_ref": check_avg_ref,
        "500_hz": check_sfreq,
    })


# ---------------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------------

summary = pd.DataFrame(summary_rows)
print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
with pd.option_context("display.max_columns", None, "display.width", 200):
    print(summary.to_string(index=False))
