"""Create test EDF files from the Dortmund originals.

For every EyesClosed EDF in ORIGINALS_DIR:
    1. remove 2-3 random EEG channels (never "Status"),
    2. add the BAD intervals from dortmund_annotations.local as annotations
       (the signal is NOT cut; the pipeline must exclude BAD intervals itself),
    3. save as <original name>_test.edf in OUTPUT_DIR,
    4. re-open the saved EDF and check the result.

The removed channels (and the seed) are written to removed_channels.csv.
The originals are only read, never changed.

Needs the edfio package for EDF export: uv add edfio
"""

import glob
import os
import random
import warnings

import mne
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------

PROJECT_DIR = r"C:\Users\merte\Desktop\chbmp-ds005385-1.0.2-mpilmbb-Data-Reading---Metadata-Table"
ORIGINALS_DIR = os.path.join(PROJECT_DIR, "zRandom Files for Checking.local", "Originals")
ANNOTATIONS_DIR = os.path.join(PROJECT_DIR, "dortmund_annotations.local")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "zRandom Files for Checking.local")

# Fixed seed: running the script again removes the same channels.
SEED = 42
N_CHANNELS_TO_REMOVE = [2, 3]


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def load_annotations_csv(annotation_file, raw):
    # Same logic as in 00_annotate_dortmund_data.py: the CSV stores onsets as
    # timestamps (measurement date + seconds), convert them back to seconds.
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
    # MNE treats every annotation starting with "bad" (any case) as bad.
    return description.lower().startswith("bad")


# ---------------------------------------------------------------------------
# FIND THE RECORDINGS
# ---------------------------------------------------------------------------

# Same search as 00_annotate_dortmund_data.py. Files starting with "._" are
# macOS metadata files (copied from a Mac), not real EDFs, so skip them.
search_pattern = os.path.join(ORIGINALS_DIR, "sub-*", "**", "eeg", "*task-EyesClosed*.edf")
edf_files = sorted(
    f for f in glob.glob(search_pattern, recursive=True)
    if not os.path.basename(f).startswith("._")
)
print(f"Found {len(edf_files)} EDF files.")
if not edf_files:
    raise FileNotFoundError(f"No EyesClosed EDF files found below: {ORIGINALS_DIR}")

rng = random.Random(SEED)
log_rows = []


# ---------------------------------------------------------------------------
# PROCESS EVERY RECORDING
# ---------------------------------------------------------------------------

for file_path in edf_files:
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    annotation_file = os.path.join(ANNOTATIONS_DIR, f"{file_name}_annotations.csv")
    output_file = os.path.join(OUTPUT_DIR, f"{file_name}_test.edf")
    print(f"\n{file_name}")

    if not os.path.exists(annotation_file):
        raise FileNotFoundError(f"No annotation CSV for this file: {annotation_file}")

    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    n_channels_before = len(raw.ch_names)

    # 1. Remove 2-3 random EEG channels, never "Status".
    eeg_channels = [
        ch for ch in raw.copy().pick("eeg").ch_names if ch != "Status"
    ]
    removed = rng.sample(eeg_channels, rng.choice(N_CHANNELS_TO_REMOVE))
    raw.drop_channels(removed)
    print(f"  Removed channels: {removed}")

    # 2. Add the BAD intervals as annotations. Annotations already stored in
    #    the original EDF are kept.
    bad_annotations = load_annotations_csv(annotation_file, raw)
    raw.set_annotations(raw.annotations + bad_annotations)
    print(f"  Added {len(bad_annotations)} BAD annotation(s).")

    # 3. Save as EDF.
    mne.export.export_raw(output_file, raw, fmt="edf", overwrite=True, verbose=False)
    print(f"  Saved to: {output_file}")

    # 4. Re-open the saved file and check it.
    check = mne.io.read_raw_edf(output_file, preload=False, verbose=False)
    saved_bad = [a for a in check.annotations if is_bad(a["description"])]
    expected_bad = [a for a in bad_annotations if is_bad(a["description"])]
    saved_onsets = np.sort([a["onset"] for a in saved_bad])
    expected_onsets = np.sort([a["onset"] for a in expected_bad])

    channels_ok = len(check.ch_names) == n_channels_before - len(removed)
    removed_gone = not any(ch in check.ch_names for ch in removed)
    count_ok = len(saved_bad) == len(expected_bad)
    onsets_ok = count_ok and np.allclose(saved_onsets, expected_onsets, atol=1e-3)

    print(
        f"  Check: channels {len(check.ch_names)} (was {n_channels_before}) "
        f"{'OK' if channels_ok else 'FAIL'} | "
        f"removed channels gone {'OK' if removed_gone else 'FAIL'} | "
        f"BAD annotations {len(saved_bad)}/{len(expected_bad)} "
        f"{'OK' if count_ok else 'FAIL'} | "
        f"onsets match CSV {'OK' if onsets_ok else 'FAIL'}"
    )

    log_rows.append({
        "file": f"{file_name}_test.edf",
        "seed": SEED,
        "n_removed": len(removed),
        "removed_channels": ";".join(removed),
        "n_bad_annotations": len(bad_annotations),
        "check_passed": channels_ok and removed_gone and count_ok and onsets_ok,
    })


# ---------------------------------------------------------------------------
# SAVE THE LOG
# ---------------------------------------------------------------------------

log_file = os.path.join(OUTPUT_DIR, "removed_channels.csv")
log = pd.DataFrame(log_rows)
log.to_csv(log_file, index=False)
print(f"\nRemoved channels written to: {log_file}")
print(f"Files passing all checks: {log['check_passed'].sum()}/{len(log)}")
