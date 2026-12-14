"""Synthetic SME logistics customer data with known causal ground truth.

The data are synthetic by design. That is a strength for a methods
project: the true individual treatment effect is known for every
customer, so each estimator can be checked against the truth instead
of only against another estimator. No real customer is represented.
"""
import numpy as np
import pandas as pd

SEED = 42
REGIONS = ["North", "Midlands", "South", "Scotland", "Wales"]
SECTORS = ["Retail", "Manufacturing", "Food and drink", "Healthcare", "Construction"]
FEATURES = [
    "employees", "monthly_shipments", "baseline_on_time_pct",
    "avg_distance_km", "contract_months", "support_tickets_90d",
    "digital_readiness", "region", "sector",
]
NUMERIC = FEATURES[:7]
CATEGORICAL = FEATURES[7:]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def make_data(n=6000, seed=SEED):
    """Return a DataFrame with confounded treatment and known effects.

    Treatment is a proactive account support and route review
    programme. Larger, busier and less satisfied customers are more
    likely to be offered it, so a naive treated minus control
    comparison is confounded. The primary outcome is annual\n    gross margin in pounds, with 12-month retention secondary.
    """
    rng = np.random.default_rng(seed)
    employees = np.clip(rng.lognormal(3.4, 0.9, n), 3, 500).round()
    monthly_shipments = np.clip(
        rng.lognormal(4.2, 0.85, n) * (employees / 40) ** 0.25, 5, 4000).round()
    baseline_on_time = np.clip(rng.normal(88, 7, n), 55, 99.5)
    avg_distance = np.clip(rng.lognormal(4.7, 0.55, n), 15, 650)
    contract_months = np.clip(rng.gamma(2.2, 11, n), 1, 96).round()
    support_tickets = rng.poisson(np.clip(2.2 + (90 - baseline_on_time) / 9, 0.3, 12))
    digital = np.clip(rng.beta(3.2, 2.4, n), 0.02, 0.99)
    region = rng.choice(REGIONS, n, p=[0.34, 0.24, 0.26, 0.09, 0.07])
    sector = rng.choice(SECTORS, n, p=[0.30, 0.24, 0.18, 0.14, 0.14])

    # Confounded assignment: need and scale raise the offer probability.
    logit_e = (
        -1.15
        + 0.38 * np.log(employees / 40)
        + 0.30 * np.log(monthly_shipments / 80)
        - 0.055 * (baseline_on_time - 88)
        + 0.16 * support_tickets
        + 0.55 * (digital - 0.55)
        + np.where(sector == "Healthcare", 0.25, 0.0)
        + np.where(region == "North", 0.15, 0.0)
    )
    propensity_true = _sigmoid(logit_e)
    treatment = rng.binomial(1, propensity_true)

    # Baseline annual gross margin without the programme, in pounds.
    # A continuous margin outcome is used as the primary endpoint
    # because binary retention alone is too noisy to learn who
    # benefits. Retention is still recorded as a secondary outcome.
    margin0_mean = (
        2100
        + 620 * np.log(monthly_shipments / 80)
        + 26 * (baseline_on_time - 88)
        - 95 * support_tickets
        + 7 * contract_months
        + 750 * (digital - 0.55)
        + 260 * np.log(employees / 40)
        - 1.1 * (avg_distance - 110)
        + np.where(sector == "Healthcare", 320, 0)
        + np.where(sector == "Food and drink", -240, 0)
        + np.where(region == "Scotland", -180, 0)
    )
    margin0_mean = np.clip(margin0_mean, 250, 9000)

    # Heterogeneous true effect in pounds of annual gross margin.
    # It peaks for customers with service problems that are fixable,
    # enough volume to matter, and enough digital readiness to act
    # on route reviews. Very small, already happy, or very low
    # readiness customers gain little.
    service_gap = np.clip((96 - baseline_on_time) / 18, 0, 1.3)
    volume = np.clip(np.log(monthly_shipments / 10) / 4.5, 0, 1.2)
    readiness = np.exp(-((digital - 0.62) ** 2) / (2 * 0.24 ** 2))
    size_factor = np.exp(-((np.log(employees) - 3.7) ** 2) / (2 * 1.0 ** 2))
    tau_true = np.clip(
        -70 + 1750 * service_gap * volume * readiness * (0.45 + 0.55 * size_factor)
        + 60 * np.clip(support_tickets, 0, 6) / 6
        + np.where(sector == "Retail", 45, 0),
        -160, 1950,
    )
    noise = rng.normal(0, 820, n)
    margin_control = margin0_mean + noise
    margin_treated = margin_control + tau_true
    margin_observed = np.where(treatment == 1, margin_treated, margin_control)

    # Secondary binary retention outcome, for description only.
    logit_retain = 0.45 + 0.00028 * (margin_observed - 2100) + 0.03 * (baseline_on_time - 88)
    retained = rng.binomial(1, _sigmoid(logit_retain))

    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "employees": employees.astype(int),
        "monthly_shipments": monthly_shipments.astype(int),
        "baseline_on_time_pct": baseline_on_time.round(2),
        "avg_distance_km": avg_distance.round(1),
        "contract_months": contract_months.astype(int),
        "support_tickets_90d": support_tickets.astype(int),
        "digital_readiness": digital.round(3),
        "region": region,
        "sector": sector,
        "treatment": treatment.astype(int),
        "retained_12m": retained.astype(int),
        "annual_margin_gbp": margin_observed.round(2),
        "propensity_true": propensity_true.round(4),
        "margin_control_true": margin_control.round(2),
        "margin_treated_true": margin_treated.round(2),
        "tau_true": tau_true.round(2),
    })
