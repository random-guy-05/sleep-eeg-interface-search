# Reproducing the sleep EEG results

Start with the [aggregate checks](README.md#check-the-released-results). The [analysis report](agentic_search/ieee_access_revision/BASELINE_AND_UNCERTAINTY_REPORT.md) documents the released comparisons. See the [revision history](REVISION_REPORT.md) for earlier experiments.

## Code and saved results

| Contents | Path |
|---|---|
| L1, univariate, greedy and one-shot selection | [`scripts/feature_selection_extension.py`](agentic_search/ieee_access_revision/scripts/feature_selection_extension.py) |
| Joint run/participant bootstrap | [`scripts/joint_uncertainty.py`](agentic_search/ieee_access_revision/scripts/joint_uncertainty.py) |
| Development exclusions and quartet overlap | [`scripts/extension_exclusion_and_overlap.py`](agentic_search/ieee_access_revision/scripts/extension_exclusion_and_overlap.py) |
| Tables and Figure 2 | [`scripts/render_feature_selection_extension.py`](agentic_search/ieee_access_revision/scripts/render_feature_selection_extension.py) |
| One-shot prompts and ten accepted responses | [`results/feature_selection_extension/one_shot/`](agentic_search/ieee_access_revision/results/feature_selection_extension/one_shot/) |
| Source choices, costs and target summaries | [`results/feature_selection_extension/`](agentic_search/ieee_access_revision/results/feature_selection_extension/) |
| Joint contrasts | [`joint_contrasts.csv`](agentic_search/ieee_access_revision/results/feature_selection_extension/joint_contrasts.csv) |
| Saved aggregate joint draws | [`macro_bootstrap_draws.npz`](agentic_search/ieee_access_revision/results/feature_selection_extension/macro_bootstrap_draws.npz) |
| Analysis report | [`BASELINE_AND_UNCERTAINTY_REPORT.md`](agentic_search/ieee_access_revision/BASELINE_AND_UNCERTAINTY_REPORT.md) |

## Regenerate tables and Figure 2

The recorded numerical environment is Python 3.14, NumPy 2.5.1, pandas 3.0.3, SciPy 1.18.0, scikit-learn 1.9.0 and PyArrow 25.0.0. The original model client was Codex CLI 0.155.1. The added comparisons used 0.158.0, requesting `gpt-6-sol` at medium effort. Sampling was not seed-controlled, and the provider did not expose immutable model weights. One-shot calls were made after the original searches.

Run from the repository root after the aggregate checks.

```sh
mkdir -p agentic_search/ieee_access_revision/paper
.venv/bin/python3 -m agentic_search.ieee_access_revision.scripts.render_feature_selection_extension
```

The older `build_paper.py` creates an earlier manuscript draft. Use the current renderer above for the added comparisons. The matching compiled PDFs are release assets.

## Verify the paper downloads

From a clone of this repository, download the two PDFs and ZIP into a separate folder. With GitHub CLI installed, run

```sh
gh release download ieee-access-v1 --dir paper-downloads --pattern '*.pdf' --pattern '*.zip'
python3 scripts/verify_release.py paper-downloads
```

If you downloaded the files manually, pass their folder to the second command. It uses only the Python standard library. It compares all three downloads against [pinned SHA-256 digests](scripts/ieee-access-v1.sha256), then checks every file against the manifest inside the ZIP without extracting it. A missing or changed file causes a nonzero exit.

### Protocol snapshot

The [protocol freeze](agentic_search/runs/protocol_freeze.json) records hashes for 26 execution files. Two files in the published ZIP differ from that record, [run_trajectories.py](agentic_search/agents/run_trajectories.py) and [make_figures.py](agentic_search/analysis/make_figures.py). The checkout preserves the ZIP versions of those files. Checking the archive and reproducing the aggregate statistics cannot establish which versions ran during the original search.

Use the manifest inside the ZIP for the original archive. The repository’s `RELEASE_SHA256.json` reflects a later wording clarification in the [baseline report](agentic_search/ieee_access_revision/BASELINE_AND_UNCERTAINTY_REPORT.md) about feature names and category labels. On the main branch, local machine paths in three historical error logs have been abbreviated to protect contact details. The logged predictions and scores are unchanged.

## Participant data

Participant-level outcomes, demographics, features, predictions, raw EEG, membership links, pretrained weights and credentials are excluded. Full fitting and resampling require authorized [Human Sleep Project/Challenge access](https://moody-challenge.physionet.org/2026/) and the corresponding private inputs. `PRIVATE_INPUT_HASHES.json` identifies the archived inputs without disclosing them.

The [pretrained-model repository](https://github.com/bdsp-core/philosophers-stone) describes extraction and its [training/development provenance](https://github.com/bdsp-core/philosophers-stone/tree/master/paper/provenance). Missing historical selection/extraction records and the unverified original checkpoint prevent complete reconstruction from raw downloads alone. Recomputing the saved-model intervals requires the corresponding private predictions; the public aggregate draws support checking the reported joint intervals.

The original searches preceded the added selectors and exclusion analyses. The focal contrasts were not preregistered.

## Inputs for authorized-data reruns

The evaluators use:

- `agentic_search/data/source_folds/<held_site>.parquet`: source institutions only, with subject ID, site, age, outcome and feature columns.
- `agentic_search/data/participants.parquet`: IDs, site, age and 539 model outputs, without outcome.
- `agentic_search/sealed/target_labels.parquet`: held-site IDs, site, age and outcome.
- `agentic_search/analysis/output/participant_predictions.parquet`: predictions from the archived searches.
- `agentic_search/ieee_access_revision/results/paired_predictions_private.parquet`: paired feedback/no-feedback predictions.
- `agentic_search/ieee_access_revision/results/feature_selection_extension/predictions_private.parquet`: added-selector predictions.
- `agentic_search/ieee_access_revision/results/pretraining_membership_private.parquet`: participant-level development matches.

Cohort reconstruction also uses historical extraction artifacts under `experiments/philosophers_stone/` and `brainbodyfm/cache/`. These inputs are private and are not supplied by this release. Downloading raw EEG alone does not restore missing historical selection logs or the original checkpoint bytes.

## Added selectors

`feature_selection_extension.py` has separate `plan`, `propose`, `source` and `target` phases. The protocol and source choices were saved before target scoring. `propose` makes model calls; the other fitting/scoring phases need authorized private data. Read the archived protocol and implementation notes before rerunning. Use a new destination for a new experiment; do not replace the saved calls or source choices.

With the original private predictions available, these commands recompute the joint intervals and test-only exclusions:

```sh
python3 -m agentic_search.ieee_access_revision.scripts.joint_uncertainty
python3 -m agentic_search.ieee_access_revision.scripts.extension_exclusion_and_overlap
```

The joint bootstrap resamples runs and test participants together. Participant draws are shared across methods; one-shot quartet indices and random-bank ordering indices are shared across hospitals. Original ten-query runs and feedback continuations share opening-batch indices. The three added one-shot/classical contrasts use the same draws as the search contrasts. Models are not refitted and source cohorts are not resampled.

## Earlier analyses

The cohort/provenance audits, metric sensitivities and matched feedback experiment remain in `agentic_search/ieee_access_revision/scripts/`. Original participant-only and run-only intervals are retained as separate conditional analyses. The current main intervals combine their two empirical variation sources; they do not account for all sources of clinical or model uncertainty.

Both authors confirmed manuscript responsibility and authorized credentialed HSP use. The source dataset's IRB approval remains distinct from access authorization. No separate ethics review or exemption determination was obtained for this secondary analysis. The related accepted non-archival AgenticLS version is disclosed in the manuscript. No journal submission is performed by this repository release.
