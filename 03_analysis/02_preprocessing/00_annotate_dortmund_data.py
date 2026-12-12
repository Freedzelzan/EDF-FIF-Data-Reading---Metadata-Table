import mne
import pandas as pd
import os
import glob
import re
import warnings
import matplotlib

# Use the Qt backend for interactive plots.
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt

# Suppress warning messages during annotation.
warnings.filterwarnings('ignore')

from src.config import BASE_DIR_DORT, DORTMUND_ANNOTATIONS_DIR
output_dir = str(DORTMUND_ANNOTATIONS_DIR)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Find Dortmund EyesClosed EDF files.
search_pattern = os.path.join(BASE_DIR_DORT, "sub-*", "**", "eeg", "*task-EyesClosed*.edf")
edf_files = sorted(glob.glob(search_pattern, recursive=True))
print(f"\nFound {len(edf_files)} EDF files.")


def get_subject_number(file_path):
    match = re.search(r"[\\/]sub-(\d+)(?:[\\/]|$)", file_path)
    return int(match.group(1)) if match else None


# Save annotations and bad channels as separate CSV files.
def get_output_paths(file_path):
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    annotation_file = os.path.join(output_dir, f"{file_name}_annotations.csv")
    bad_channels_file = os.path.join(output_dir, f"{file_name}_bad_channels.csv")
    return annotation_file, bad_channels_file


def load_annotations_csv(annotation_file, raw):
    # Load annotations, including empty files and EDFs without measurement dates.
    df = pd.read_csv(annotation_file)
    meas_date = raw.info["meas_date"]
    if df.empty:
        return mne.Annotations([], [], [], orig_time=meas_date)

    # Convert saved timestamps back to seconds.
    try:
        onset = df["onset"].astype(float).to_numpy()
    except ValueError:
        reference = (
            pd.Timestamp(meas_date).tz_convert(None)
            if meas_date is not None
            else pd.Timestamp("1970-01-01")
        )
        onset = (
            (pd.to_datetime(df["onset"]) - reference).dt.total_seconds().to_numpy()
        )
    return mne.Annotations(
        onset=onset,
        duration=df["duration"].to_numpy(),
        description=df["description"].astype(str).to_numpy(),
        orig_time=meas_date,
    )


# Mode 1 annotates new files; mode 2 screens only bad channels.
while True:
    mode = input(
        "Choose a mode:\n"
        "  1 = annotate new files (bad intervals + bad channels)\n"
        "  2 = screen already annotated files for bad channels only\n"
        "Mode (1/2): "
    ).strip()
    if mode in ("1", "2"):
        break
    print("Please enter 1 or 2.")

if mode == "1":
    # Resume after the last checked subject.
    while True:
        try:
            last_checked_subject = int(
                input("What is the subject number of the last file you checked? ")
            )
            if last_checked_subject < 0:
                raise ValueError
            break
        except ValueError:
            print("Please enter a non-negative whole number.")

    edf_files = [
        file_path
        for file_path in edf_files
        if (subject_number := get_subject_number(file_path)) is not None
        and subject_number > last_checked_subject
    ]
    print(f"Starting with subjects after sub-{last_checked_subject:03d}: ")
else:
    # Skip completed bad-channel files unless explicitly requested.
    skip_done = input(
        "Skip files that already have a bad-channels CSV? (Y/n): "
    ).strip().lower() != "n"
    edf_files = [
        file_path
        for file_path in edf_files
        if os.path.exists(get_output_paths(file_path)[0])
        and not (skip_done and os.path.exists(get_output_paths(file_path)[1]))
    ]
    print("Files to screen for bad channels, subjects: ")

selected_subjects = sorted(
    {get_subject_number(file_path) for file_path in edf_files}
)
print(", ".join(f"sub-{subject:03d}" for subject in selected_subjects))
print(f"{len(edf_files)} file(s) to open.")

if not edf_files:
    raise FileNotFoundError(
        f"No EyesClosed EDF files left to open below: {BASE_DIR_DORT}"
    )

# Process each EDF file in sequence.
for file_path in edf_files:
    print(f"\nOpening: {file_path}")
    annotation_file, bad_channels_file = get_output_paths(file_path)

    # Load the signal for interactive annotation.
    raw = mne.io.read_raw_edf(file_path, preload=True)

    # Restore previously saved annotations and bad channels.
    if os.path.exists(annotation_file):
        raw.set_annotations(load_annotations_csv(annotation_file, raw))
        print(f"Loaded {len(raw.annotations)} saved annotation(s).")
    if os.path.exists(bad_channels_file):
        saved_bads = pd.read_csv(bad_channels_file)["channel"].astype(str).tolist()
        raw.info["bads"] = [ch for ch in saved_bads if ch in raw.ch_names]
        print(f"Loaded saved bad channels: {raw.info['bads']}")

    # Keep the window open until it is closed.
    raw.plot(block=True)

    # Save bad intervals.
    raw.annotations.to_data_frame().to_csv(annotation_file, index=False)
    print(f"Annotations saved to: {annotation_file}")

    # Save bad channels, including an empty list.
    pd.DataFrame({"channel": raw.info["bads"]}).to_csv(bad_channels_file, index=False)
    print(f"Bad channels {raw.info['bads']} saved to: {bad_channels_file}")
