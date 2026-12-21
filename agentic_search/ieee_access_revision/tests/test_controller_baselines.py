import numpy as np
import pandas as pd

from agentic_search.analysis.scripts.participant_bootstrap import fixed_baselines, holm_adjust


def test_robust_selectors_are_method_specific():
    metrics = pd.DataFrame({
        "method": ["random_source_robust"] * 2 + ["taxonomy_diverse_robust"] * 3,
        "selector": ["source_robust", "robust", "robust", "source_robust", "robust"],
        "budget": [10, 10, 25, 25, 100],
        "held_site": "A",
        "selected_C": 1.0,
        "target_auc": 0.5,
        "quartet_key": "fixture",
        "seed": range(5),
    })
    selected = fixed_baselines(metrics, (10, 25))
    assert selected.model.tolist() == ["random", "taxonomy"]
    assert selected.seed.tolist() == [0, 2]
    assert "model" not in metrics


def test_holm_retains_input_order_ties_and_upper_bound():
    np.testing.assert_allclose(holm_adjust([0.8, 0.01, 0.01, 0.7]), [1, 0.04, 0.04, 1])
