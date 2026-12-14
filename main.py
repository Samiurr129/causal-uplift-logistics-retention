"""Run the full causal uplift analysis and write outputs.

Usage:
    python main.py
"""
import json
from pathlib import Path

from src.causal import run_all
from src.charts import make_charts

ROOT = Path(__file__).resolve().parent


def main():
    result = run_all()
    summary = result["summary"]
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    with open(ROOT / "outputs" / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    result["test"].to_csv(ROOT / "outputs" / "test_scored.csv", index=False)
    result["balance"].to_csv(ROOT / "outputs" / "covariate_balance.csv")
    result["deciles"].to_csv(ROOT / "outputs" / "cate_deciles.csv", index=False)
    result["policies"].to_csv(ROOT / "outputs" / "policy_summary.csv", index=False)
    result["qini"].to_csv(ROOT / "outputs" / "uplift_curve.csv", index=False)
    make_charts(result, ROOT / "figures")
    est = summary["estimators_test"]
    print(f"Customers: {summary['n']} (test {summary['n_test']})")
    print(f"True ATE on test set: £{summary['true_ate_test']:,.0f}")
    for name, value in est.items():
        print(f"{name}: £{value:,.0f}")
    print(f"AIPW 95% CI: £{summary['aipw_ci95'][0]:,.0f} to £{summary['aipw_ci95'][1]:,.0f}")
    print(f"CATE correlation with truth: {summary['cate_correlation_test']:.3f}")
    print("Wrote outputs/ and figures/")


if __name__ == "__main__":
    main()
