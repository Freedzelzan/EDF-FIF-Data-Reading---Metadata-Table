# Project: Healthy Ageing EEG – Multi-dataset Preprocessing & Microstates

## Who / context
- I'm Mert (student assistant / HiWi, CAU Kiel, MSc Electrical & Information Engineering). I write the Python code.
- Supervisor: **Fred** (Dr. Frederic von Wegner, UNSW). Collaborator: **Gesine** (Dr. Gesine Hermann, Neurology, UKSH Kiel). She does the manual annotation of the Dortmund data and her time is limited, so keep the tools she uses simple and robust.
- We talk by email in English. Code, comments and commit messages are in English.
- Goal: clean resting-state (eyes-closed) EEG from three datasets → microstate analysis (backfitting) for a healthy-ageing study.

## Datasets (paths come from `src/config.py`)
| Dataset | Config var | Format / layout | Sampling rate |
|---|---|---|---|
| Dortmund (OpenNeuro ds005385 v1.0.2) | `BASE_DIR_DORT` | BIDS, EDF, `sub-XXX/ses-X/eeg/*task-EyesClosed_acq-{pre,post}_eeg.edf`. Has a non-EEG `Status` channel → drop it | 1000 Hz |
| Cuba (CHBMP) | `BASE_DIR_CHBMP` | `.fif`, flat folder. `subject_info` can be `None` → handle it | 200 Hz |
| MPI-LEMON (mpilmbb) | `BASE_DIR_MPI` (`.../preprocessed`) | EEGLAB `.set/.fdt` | 250 Hz |

- Demographics: `DEMO_CHBMP` (csv), `DEMO_DORT` (participants.tsv), `DEMO_MPI` (LEMON META csv).
- Folders: `02_data/00_download` (raw), `02_data/01_prepdata` (outputs), `02_data/02_metadata`, `03_analysis` (scripts), `04_results`.
- Always use the `src.config` paths. Don't hard-code local drive paths (e.g. `E:\...`).
- Tooling: Python with MNE, pandas, `uv` (`pyproject.toml`, `uv.lock`).

## Repo layout (03_analysis)
- `00_File Type Based Data Reading/`, `00_Project Based Data Reading/`, `01_MasterTable/`: metadata extraction → Excel/metadata tables (done, mostly legacy).
- `02_preprocessing/00_annotate_dortmund_data.py`: interactive annotation tool. Opens each Dortmund EyesClosed EDF with `raw.plot(block=True)` (QtAgg) and asks which subject to resume after. Saves `{file}_annotations.csv` to `02_data/01_prepdata/00_dortmund_annotations_artifacts/`.
- `02_preprocessing/01_unify_eeg_format.py`: **stub**. Plan: read all 3 datasets, unify the channels (30 ch), save as .fif. Use MNE-BIDS.
- `02_preprocessing/02_Preprocessing.py`: early Dortmund-only version (1–30 Hz, resample to 250 Hz, avg ref, save .fif). **Outdated**, it doesn't match the agreed pipeline below and has a hard-coded `E:\` path.
- `02_preprocessing/Mert's Test File/`: my test/scratch scripts.
- `03_microstateanalysis/00_microstates.py`: microstate analysis (later stage).

## Agreed preprocessing pipeline (Fred, Nov 2026; Gesine agreed)
1. Load raw. **Sampling rate:** downsample to the nearest rate to 500 Hz **without upsampling**. In practice: Dortmund 1000 → 500 Hz, Cuba stays at 200 Hz, LEMON stays at 250 Hz. Gesine's point: ICA/artefact removal benefits from higher temporal resolution, so don't downsample aggressively before ICA.
2. Notch filter at 50 or 60 Hz, depending on the dataset's mains frequency (Cuba 60 Hz, Germany 50 Hz). Check this per dataset.
3. 1–100 Hz band-pass copy for ICA + average reference.
   - ⚠️ Cuba at 200 Hz has its Nyquist at 100 Hz, so a 100 Hz low-pass isn't possible there. Use a lower cutoff (e.g. ~90 Hz) and flag this to Fred.
4. Mark **bad channels**: automated first (peak-to-peak amplitude, correlation with neighbours), then visual review. The time window for amplitude-outlier detection must not be too short, because loose electrodes cause slow drifts. Open question from Fred: is this still a problem after the 1 Hz high-pass? Spatial interpolation is the preferred fix for a single bad channel when the others are clean (Fred).
5. Mark **bad intervals** (manual and/or automated). For Dortmund, use Gesine's manual annotation CSVs.
6. Make a 1–40 Hz band-pass copy with the same bad-channel and bad-interval markers.
7. Run ICA on the 1–100 Hz copy. Use **MNE-ICALabel** to exclude artefact components (eye, muscle, …). ICLabel expects average-referenced 1–100 Hz data. Remove the bad markings before ICA.
8. Apply the ICA solution to the 1–40 Hz copy.
9. Interpolate bad channels.
10. Common average reference (now including the interpolated channels).
11. Save: cleaned data (`.fif`), the ICA solution, a JSON log of what was removed and why, and an HTML quality-check report (`mne.Report`).
12. **Sampling rate harmonisation** happens at the end, at the earliest after ICA, probably right before microstate backfitting. The target is not decided yet; the lowest common rate (200 Hz) is the candidate. Never upsample.

## Testing (from my meeting notes with Fred)
- Copy 2–3 test files, randomly delete 2–3 channels, add some bad markings, and check that the pipeline handles them correctly. The data is never edited in place.

## Current task: bad-channel export in `00_annotate_dortmund_data.py` (promised to Gesine, Dec 2026)
- Keep annotations in the existing `{file}_annotations.csv`. Write bad channels to a **separate** `{file}_bad_channels.csv` (from `raw.info['bads']`) per recording.
- Before plotting a file that was already reviewed, **load its existing annotations** (`mne.read_annotations` / `raw.set_annotations`). Gesine then sees her bad intervals and only clicks the bad channels.
  - Bug to fix: right now, re-opening a file overwrites its annotation CSV with an empty one.
- Add a mode that goes through only the already-annotated files (and optionally skips files that already have a `_bad_channels.csv`), so Gesine can screen them for bad channels quickly. She tracks progress in a Google Spreadsheet column.
- When it's done: test it on a few files, then email Gesine. After this, the manual part for Dortmund should be complete and the rest can run automatically.

## Open questions (to clarify with Fred/Gesine)
- Final harmonised sampling rate and where exactly in the pipeline it goes.
- Are slow-drift bad channels still an issue with the 1 Hz high-pass? Which window length should the automated detection use (e.g. 2 s)?
- Low-pass cutoff for the Cuba data (Nyquist = 100 Hz).
- The 30-channel unification in `01_unify_eeg_format.py`: which common channel set to use across the datasets.

## How to work with me
- Follow `CLAUDE.local.md`: think before coding, simplicity first, surgical changes, verifiable goals.
- Match the existing script style: top-to-bottom scripts, clear comments explaining *why*, print status messages.
- Don't overwrite raw or manual annotation data. Ask before anything destructive.
- When something conflicts with the agreed pipeline above, point it out instead of silently picking one version.
