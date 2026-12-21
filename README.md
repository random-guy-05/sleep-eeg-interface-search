# Language-Model Feature Selection for a Sleep-EEG Foundation Model

Arnav Mana and Ivan Habib, Los Gatos High School.

We selected four of 539 physiological features at two hospitals, fit a logistic regression model and tested it at the third. We repeated the comparison with each hospital held out in turn. The study included 338 participants.

**The best-performing selection method varied by hospital.** With ten evaluations, language-model search averaged 0.630 AUROC and random search averaged 0.564. The 95% interval for the difference included zero (−0.0034 to 0.1374).

[Manuscript](https://github.com/random-guy-05/sleep-eeg-interface-search/releases/download/ieee-access-v1/IEEE_Access_Main.pdf) · [Supplement](https://github.com/random-guy-05/sleep-eeg-interface-search/releases/download/ieee-access-v1/IEEE_Access_Supplement.pdf) · [Release archive](https://github.com/random-guy-05/sleep-eeg-interface-search/releases/tag/ieee-access-v1) · [Search protocol](agentic_search/README.md) · [Results and limitations](agentic_search/RESULTS.md)

## Results

Each method selected four features for the same L2 logistic regression model. Scores are age-conditioned AUROCs, averaged equally across hospitals.

| Method | Macro AUROC | Feature-selection work per hospital |
|---|---:|---|
| One-shot language model | 0.619 | No performance evaluations for feature choice |
| L1 selection | 0.605 | 51–59 pooled-source path fits |
| Univariate top-four | 0.575 | 539 singleton evaluations |
| Greedy forward | 0.604 | 2,150 subset evaluations |
| Language-model search | 0.630 | 10 subset evaluations |
| Random search | 0.564 | 10 subset evaluations |
| Evolutionary search | 0.550 | 10 subset evaluations |
| Taxonomy-diverse search | 0.607 | 10 subset evaluations |

The one-shot score averages ten calls, each tested at all three hospitals. Costs exclude final fitting and tuning. Intervals use 50,000 joint draws of runs and test participants, keeping source fits fixed.

The cohort was enriched for the outcome. At S0001, 121 of 128 participants matched the broader development list. Excluding them left seven people and four eligible pairs. The original extraction checkpoint remains unverified. These results cannot establish independent validation at all three hospitals or equivalence between methods.

[All comparisons and exclusions](agentic_search/ieee_access_revision/BASELINE_AND_UNCERTAINTY_REPORT.md) · [Joint intervals](agentic_search/ieee_access_revision/results/feature_selection_extension/joint_contrasts.csv) · [Bootstrap code](agentic_search/ieee_access_revision/scripts/joint_uncertainty.py)

## Check the released results

Run these checks from the repository root with Python 3.14. They use saved aggregates and require no patient records or model credentials.

```sh
python3 -m venv .venv
.venv/bin/python3 -m pip install -r requirements.lock.txt
.venv/bin/python3 -m pytest agentic_search/ieee_access_revision/tests -q
.venv/bin/python3 agentic_search/ieee_access_revision/reproducibility/checks/verify_current_results.py
```

The [reproduction guide](REVISION_README.md) covers the code, saved draws, figures, archive verification and restricted inputs. Two archived scripts differ from the [protocol snapshot](REVISION_README.md#protocol-snapshot). The checks above cannot establish which versions ran originally.

## Related studies

- [STAGES](brainbodyfm/stages/) evaluates concurrent cognitive outcomes using restricted data.
- [PhysioNet 2026](physionet-2026/) predicts future cognitive impairment from overnight recordings. [Alternative implementation](physionet-2026/mil/)

## Attribution

The authors report no external funding or conflicts. Preserve notices in copied files and cite the model and dataset publications described in the manuscript. Third-party model, data and software terms remain separate. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No model weights or IEEE template assets are included in this code repository, and no blanket license is asserted for previously unlicensed research code.
