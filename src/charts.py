"""Charts saved as PNGs from the actual run."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

TEAL = "#0F766E"
AMBER = "#D97706"
SLATE = "#475569"
RED = "#B91C1C"
sns.set_theme(style="whitegrid")


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_charts(result, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    test = result["test"]
    summary = result["summary"]

    # 1 Propensity overlap
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for label, colour in [(1, TEAL), (0, AMBER)]:
        subset = test[test.treatment == label]
        ax.hist(subset.propensity_est, bins=28, alpha=0.65, color=colour,
                label="Programme" if label else "No programme")
    ax.set_xlabel("Estimated propensity score")
    ax.set_ylabel("Customers")
    ax.set_title("Propensity overlap: both arms exist across the score range")
    ax.legend(frameon=False)
    _save(fig, outdir / "01_propensity_overlap.png")

    # 2 Balance love plot
    balance = result["balance"].sort_values("before")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(balance))
    ax.scatter(balance.before, y, color=RED, label="Before weighting", zorder=3)
    ax.scatter(balance.after_ipw, y, color=TEAL, label="After IPW", zorder=3)
    for i, (_, row) in enumerate(balance.iterrows()):
        ax.plot([row.before, row.after_ipw], [i, i], color=SLATE, alpha=0.4)
    ax.axvline(0, color=SLATE, lw=1)
    ax.axvspan(-0.1, 0.1, color=TEAL, alpha=0.08)
    ax.set_yticks(y, balance.index)
    ax.set_xlabel("Standardised mean difference")
    ax.set_title("Covariate balance before and after inverse probability weighting")
    ax.legend(frameon=False)
    _save(fig, outdir / "02_covariate_balance.png")

    # 3 Estimators against truth
    est = summary["estimators_test"]
    names = list(est) + ["True ATE (synthetic ground truth)"]
    values = list(est.values()) + [summary["true_ate_test"]]
    colours = [RED, SLATE, AMBER, TEAL, "#0F172A"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.barh(names, values, color=colours)
    ax.errorbar(est["AIPW (doubly robust)"], 3,
                xerr=1.96 * summary["aipw_se"], color="#0F172A", capsize=5)
    for bar, value in zip(bars, values):
        ax.text(value + 9, bar.get_y() + bar.get_height() / 2,
                f"£{value:,.0f}", va="center", fontsize=10)
    ax.set_xlim(0, max(values) * 1.22)
    ax.set_xlabel("Estimated effect on annual gross margin (£ per customer)")
    ax.set_title("Naive comparison overstates the effect; AIPW lands near the truth")
    _save(fig, outdir / "03_estimators_vs_truth.png")

    # 4 CATE deciles: predicted against true
    dec = result["deciles"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = dec.decile + 1
    ax.plot(x, dec.cate_pred_mean, marker="o", color=TEAL, label="Mean predicted CATE")
    ax.plot(x, dec.tau_true_mean, marker="s", color="#0F172A", label="Mean true effect")
    ax.plot(x, dec.aipw_mean, marker="^", color=AMBER, label="Mean AIPW score")
    ax.axhline(450, color=RED, ls="--", label="Programme cost (£450)")
    ax.set_xlabel("Predicted-effect decile (1 is lowest)")
    ax.set_ylabel("£ per customer")
    ax.set_title("Ranking works: higher predicted deciles truly gain more")
    ax.legend(frameon=False, fontsize=9)
    _save(fig, outdir / "04_cate_deciles.png")

    # 5 Qini style uplift curve
    qini = result["qini"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(qini.share_targeted * 100, qini.extra_margin_per_customer_gbp,
            color=TEAL, lw=2.2, label="Target by predicted CATE")
    random_line = qini.share_targeted * summary["estimators_test"]["AIPW (doubly robust)"]
    ax.plot(qini.share_targeted * 100, random_line, color=SLATE, ls="--",
            label="Random targeting at the AIPW average effect")
    ax.set_xlabel("Share of customers targeted (%)")
    ax.set_ylabel("Extra margin (£ per customer in full population)")
    ax.set_title("Uplift curve: early targeting captures most of the gain")
    ax.legend(frameon=False, fontsize=9)
    _save(fig, outdir / "05_uplift_curve.png")

    # 6 Policy net benefit
    pol = result["policies"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(pol.share * 100, pol.true_net_per_customer, marker="o",
            color=TEAL, label="Target by model (true net)")
    ax.plot(pol.share * 100, pol.oracle_true_net_per_customer, marker="s",
            color="#0F172A", label="Oracle ranking (true net)")
    ax.plot(pol.share * 100, pol.est_net_per_customer, marker="^",
            color=AMBER, label="Target by model (estimated net)")
    ax.axhline(0, color=RED, lw=1)
    ax.set_xlabel("Share targeted (%)")
    ax.set_ylabel("Net benefit (£ per customer in full population)")
    ax.set_title("Treat-all loses money at £450; narrow targeting can pay")
    ax.legend(frameon=False, fontsize=9)
    _save(fig, outdir / "06_policy_net_benefit.png")
