import numpy as np

from src.causal import aipw_scores, policy_summary
from src.data import make_data


def test_data_shape_and_ground_truth():
    df = make_data(n=800, seed=1)
    assert len(df) == 800
    assert df.treatment.isin([0, 1]).all()
    # Observed margin equals the potential outcome for the arm received.
    expected = np.where(df.treatment == 1,
                        df.margin_treated_true, df.margin_control_true)
    assert np.allclose(df.annual_margin_gbp, expected, atol=0.02)
    assert np.allclose(df.tau_true,
                       df.margin_treated_true - df.margin_control_true, atol=0.02)


def test_aipw_recovers_constant_effect_without_confounding():
    rng = np.random.default_rng(0)
    n = 4000
    t = rng.binomial(1, 0.5, n).astype(float)
    y = 100 + 50 * t + rng.normal(0, 10, n)
    scores = aipw_scores(y, t, np.full(n, 0.5),
                         np.full(n, 100.0), np.full(n, 150.0))
    assert abs(scores.mean() - 50) < 3


def test_policy_summary_targets_highest_cate():
    import pandas as pd
    frame = pd.DataFrame({
        "cate_pred": [900, 100, 0, -50],
        "tau_true": [800, 200, 0, 0],
        "aipw_score": [850, 150, 10, -10],
    })
    out = policy_summary(frame, share=0.25, cost_per_treated=450)
    assert out["n_targeted"] == 1
    assert out["true_net_per_customer"] == (800 - 450) / 4
