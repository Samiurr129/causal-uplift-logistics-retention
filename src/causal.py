"""Cross-fitted doubly robust estimation and DR-learner uplift.

Identification rests on three assumptions, stated plainly:
1. No unmeasured confounding given the recorded covariates.
2. Overlap: every customer type has a real chance of each arm.
3. Consistency: the programme is the same intervention for all.

Synthetic ground truth lets this project check, not just assume,
how close each estimator lands to the true effect.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL, FEATURES, NUMERIC, SEED, make_data


def _preprocessor(scale=False):
    numeric = Pipeline([("scale", StandardScaler())]) if scale else "passthrough"
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def propensity_model():
    return Pipeline([
        ("prep", _preprocessor(scale=True)),
        ("model", LogisticRegression(max_iter=1000)),
    ])


def outcome_model():
    return Pipeline([
        ("prep", _preprocessor()),
        ("model", HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.07, max_leaf_nodes=31,
            min_samples_leaf=40, random_state=SEED)),
    ])


def cate_model():
    return Pipeline([
        ("prep", _preprocessor()),
        ("model", HistGradientBoostingRegressor(
            max_iter=140, learning_rate=0.04, max_leaf_nodes=7,
            min_samples_leaf=120, l2_regularization=1.0, random_state=SEED)),
    ])


def aipw_scores(y, t, e, mu0, mu1):
    """Doubly robust pseudo-outcome for each customer."""
    e = np.clip(e, 0.02, 0.98)
    return (mu1 - mu0
            + t * (y - mu1) / e
            - (1 - t) * (y - mu0) / (1 - e))


def _fit_nuisances(train):
    e_model = propensity_model().fit(train[FEATURES], train["treatment"])
    mu1_model = outcome_model().fit(
        train.loc[train.treatment == 1, FEATURES],
        train.loc[train.treatment == 1, "annual_margin_gbp"])
    mu0_model = outcome_model().fit(
        train.loc[train.treatment == 0, FEATURES],
        train.loc[train.treatment == 0, "annual_margin_gbp"])
    return e_model, mu0_model, mu1_model


def _predict_nuisances(models, frame):
    e_model, mu0_model, mu1_model = models
    return (e_model.predict_proba(frame[FEATURES])[:, 1],
            mu0_model.predict(frame[FEATURES]),
            mu1_model.predict(frame[FEATURES]))


def cross_fitted_pseudo(train, folds=5):
    """Out-of-fold pseudo-outcomes on the training set for the DR-learner."""
    pseudo = np.zeros(len(train))
    splitter = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    positions = np.arange(len(train))
    for fit_idx, hold_idx in splitter.split(train, train["treatment"]):
        models = _fit_nuisances(train.iloc[fit_idx])
        hold = train.iloc[hold_idx]
        e, mu0, mu1 = _predict_nuisances(models, hold)
        pseudo[hold_idx] = aipw_scores(
            hold["annual_margin_gbp"].to_numpy(float),
            hold["treatment"].to_numpy(float), e, mu0, mu1)
    return pseudo


def smd(frame, weights=None):
    """Standardised mean differences for numeric covariates."""
    rows = {}
    treated = frame.treatment.to_numpy() == 1
    for col in NUMERIC:
        x = frame[col].to_numpy(float)
        if weights is None:
            m1, m0 = x[treated].mean(), x[~treated].mean()
            v1, v0 = x[treated].var(ddof=1), x[~treated].var(ddof=1)
        else:
            w = weights
            m1 = np.average(x[treated], weights=w[treated])
            m0 = np.average(x[~treated], weights=w[~treated])
            v1 = np.average((x[treated] - m1) ** 2, weights=w[treated])
            v0 = np.average((x[~treated] - m0) ** 2, weights=w[~treated])
        rows[col] = (m1 - m0) / np.sqrt((v1 + v0) / 2)
    return pd.Series(rows)


def qini_curve(frame, score_col="cate_pred"):
    """Cumulative uplift curve using doubly robust scores.

    At each targeted share, the curve shows the estimated extra
    annual margin per customer in the full population if the
    top-ranked customers by predicted effect are treated.
    """
    ordered = frame.sort_values(score_col, ascending=False).reset_index(drop=True)
    gains = ordered["aipw_score"].to_numpy()
    shares = (np.arange(1, len(ordered) + 1)) / len(ordered)
    cumulative = np.cumsum(gains) / len(ordered) * 1000
    return pd.DataFrame({"share_targeted": shares,
                         "extra_margin_per_customer_gbp": cumulative / 1000})


def policy_summary(test, share, cost_per_treated=450):
    """Estimated and true net benefit of targeting the top share."""
    k = max(1, int(round(share * len(test))))
    top = test.nlargest(k, "cate_pred")
    oracle = test.nlargest(k, "tau_true")
    def net(frame, col):
        return float((frame[col].sum()
                      - len(frame) * cost_per_treated) / len(test))
    return {
        "share": share, "n_targeted": k,
        "est_net_per_customer": net(top, "aipw_score"),
        "true_net_per_customer": net(top, "tau_true"),
        "oracle_true_net_per_customer": net(oracle, "tau_true"),
        "treat_all_true_net_per_customer": float(
            test.tau_true.mean() - cost_per_treated),
        "mean_cate_pred_targeted": float(top.cate_pred.mean()),
        "mean_tau_true_targeted": float(top.tau_true.mean()),
    }


def run_all(n=6000, seed=SEED):
    data = make_data(n=n, seed=seed)
    train, test = train_test_split(
        data, test_size=0.30, random_state=seed, stratify=data["treatment"])
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True).copy()

    # DR-learner: cross-fitted pseudo-outcomes, then a regressor.
    pseudo_train = cross_fitted_pseudo(train)
    learner = cate_model().fit(train[FEATURES], np.clip(pseudo_train, -4500, 4500))

    # Nuisances fitted on train only, applied to the held-out test set.
    models = _fit_nuisances(train)
    e, mu0, mu1 = _predict_nuisances(models, test)
    test["propensity_est"] = e
    test["mu0"] = mu0
    test["mu1"] = mu1
    test["cate_pred"] = np.clip(learner.predict(test[FEATURES]), -350, 2100)
    y = test.annual_margin_gbp.to_numpy(float)
    t = test.treatment.to_numpy(float)
    test["aipw_score"] = aipw_scores(y, t, e, mu0, mu1)

    e_clip = np.clip(e, 0.02, 0.98)
    ipw_weights = np.where(t == 1, 1 / e_clip, 1 / (1 - e_clip))
    estimators = {
        "Naive difference": float(y[t == 1].mean() - y[t == 0].mean()),
        "Regression adjustment": float((mu1 - mu0).mean()),
        "IPW (clipped)": float(
            np.average(y[t == 1], weights=1 / e_clip[t == 1])
            - np.average(y[t == 0], weights=1 / (1 - e_clip[t == 0]))),
        "AIPW (doubly robust)": float(test.aipw_score.mean()),
    }
    aipw_se = float(test.aipw_score.std(ddof=1) / np.sqrt(len(test)))

    # Placebo refutation: shuffle treatment, the effect should vanish.
    rng = np.random.default_rng(seed + 7)
    placebo = []
    for _ in range(8):
        train_p = train.copy()
        test_p = test.copy()
        train_p["treatment"] = rng.permutation(train_p["treatment"].to_numpy())
        test_p["treatment"] = rng.permutation(test_p["treatment"].to_numpy())
        e_p, mu0_p, mu1_p = _predict_nuisances(_fit_nuisances(train_p), test_p)
        placebo.append(aipw_scores(
            test_p.annual_margin_gbp.to_numpy(float),
            test_p.treatment.to_numpy(float), e_p, mu0_p, mu1_p).mean())

    balance_before = smd(test)
    balance_after = smd(test, weights=ipw_weights)

    cate_corr = float(np.corrcoef(test.cate_pred, test.tau_true)[0, 1])
    cate_mae = float(np.abs(test.cate_pred - test.tau_true).mean())
    decile = pd.qcut(test.cate_pred, 10, labels=False)
    decile_table = test.groupby(decile).agg(
        cate_pred_mean=("cate_pred", "mean"),
        tau_true_mean=("tau_true", "mean"),
        aipw_mean=("aipw_score", "mean"),
        n=("customer_id", "size")).reset_index(names="decile")

    policies = pd.DataFrame([
        policy_summary(test, s) for s in
        [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]])

    summary = {
        "seed": seed, "n": int(len(data)),
        "n_train": int(len(train)), "n_test": int(len(test)),
        "treated_share": float(data.treatment.mean()),
        "retention_treated": float(data.loc[data.treatment == 1, "retained_12m"].mean()),
        "retention_control": float(data.loc[data.treatment == 0, "retained_12m"].mean()),
        "true_ate_all": float(data.tau_true.mean()),
        "true_ate_test": float(test.tau_true.mean()),
        "estimators_test": estimators,
        "aipw_se": aipw_se,
        "aipw_ci95": [estimators["AIPW (doubly robust)"] - 1.96 * aipw_se,
                      estimators["AIPW (doubly robust)"] + 1.96 * aipw_se],
        "propensity_auc_test": float(roc_auc_score(t, e)),
        "propensity_min": float(e.min()), "propensity_max": float(e.max()),
        "propensity_share_outside_02_98": float(((e < 0.02) | (e > 0.98)).mean()),
        "outcome_r2_test": float(r2_score(y, np.where(t == 1, mu1, mu0))),
        "outcome_mae_test": float(mean_absolute_error(
            y, np.where(t == 1, mu1, mu0))),
        "max_abs_smd_before": float(balance_before.abs().max()),
        "max_abs_smd_after_ipw": float(balance_after.abs().max()),
        "cate_correlation_test": cate_corr,
        "cate_mae_test": cate_mae,
        "cate_pred_mean_test": float(test.cate_pred.mean()),
        "placebo_mean": float(np.mean(placebo)),
        "placebo_sd": float(np.std(placebo)),
        "top_decile_tau_true": float(decile_table.tau_true_mean.iloc[-1]),
        "bottom_decile_tau_true": float(decile_table.tau_true_mean.iloc[0]),
    }
    return {
        "data": data, "train": train, "test": test, "summary": summary,
        "balance": pd.DataFrame({"before": balance_before,
                                 "after_ipw": balance_after}),
        "deciles": decile_table, "policies": policies,
        "qini": qini_curve(test),
        "learner": learner, "models": models,
    }
