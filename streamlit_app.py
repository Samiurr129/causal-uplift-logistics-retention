"""Interactive demo: causal uplift targeting for logistics retention.

Run:
    streamlit run streamlit_app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.causal import policy_summary, run_all

st.set_page_config(page_title="Causal Uplift: Logistics Retention",
                   page_icon="🎯", layout="wide")


@st.cache_resource(show_spinner="Fitting cross-fitted causal models...")
def load():
    return run_all()


result = load()
summary = result["summary"]
test = result["test"]
est = summary["estimators_test"]

st.title("Causal Uplift Targeting for Logistics Customer Retention")
st.caption(
    "Does a proactive account support and route review programme cause "
    "higher annual gross margin, and which SME customers should get it "
    "first? Synthetic data with known ground truth, seed 42, so every "
    "estimate can be checked against the truth. By Samiur Rahman, "
    "Doctoral Researcher, University of Gloucestershire.")

share = st.sidebar.slider("Share of customers targeted (%)", 5, 100, 15, step=5)
cost = st.sidebar.slider("Programme cost per treated customer (£)",
                         100, 900, 450, step=25)
sector = st.sidebar.selectbox("Sector focus for the customer table",
                              ["All sectors"] + sorted(test.sector.unique()))
policy = policy_summary(test, share / 100, cost_per_treated=cost)

k1, k2, k3, k4 = st.columns(4)
k1.metric("True average effect (test)", f"£{summary['true_ate_test']:,.0f}")
k2.metric("AIPW estimate", f"£{est['AIPW (doubly robust)']:,.0f}",
          delta=f"naive £{est['Naive difference']:,.0f}")
k3.metric(f"Net per customer, top {share}%",
          f"£{policy['true_net_per_customer']:,.0f}",
          delta=f"estimated £{policy['est_net_per_customer']:,.0f}")
k4.metric("Treat-all net per customer",
          f"£{policy['treat_all_true_net_per_customer']:,.0f}")

st.info(
    "Reading the headline: treated customers look far more profitable "
    "in a naive comparison because larger, busier customers were more "
    "likely to be offered the programme. Adjusting for confounding "
    "brings the estimate close to the known truth, and the average "
    "effect is below the programme cost, so targeting matters more "
    "than rolling out to everyone.")

tab1, tab2, tab3 = st.tabs(
    ["Estimators and balance", "Who benefits", "Targeting policy"])

with tab1:
    left, right = st.columns(2)
    names = list(est) + ["True ATE (ground truth)"]
    values = list(est.values()) + [summary["true_ate_test"]]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h",
                           marker_color=["#B91C1C", "#475569", "#D97706",
                                         "#0F766E", "#0F172A"]))
    fig.update_layout(title="Effect estimates against the known truth (£)",
                      xaxis_title="£ per customer", height=380)
    left.plotly_chart(fig, use_container_width=True)
    bal = result["balance"].reset_index(names="covariate")
    bal_long = bal.melt(id_vars="covariate", value_vars=["before", "after_ipw"],
                        var_name="stage", value_name="smd")
    fig2 = px.scatter(bal_long, x="smd", y="covariate", color="stage",
                      title="Covariate balance (standardised mean difference)")
    fig2.add_vline(x=0, line_color="#475569")
    fig2.update_layout(height=380)
    right.plotly_chart(fig2, use_container_width=True)
    st.write(
        f"Propensity AUC {summary['propensity_auc_test']:.3f}. "
        f"Largest imbalance falls from {summary['max_abs_smd_before']:.3f} "
        f"to {summary['max_abs_smd_after_ipw']:.3f} after weighting. "
        f"Placebo check with shuffled treatment: mean "
        f"£{summary['placebo_mean']:,.0f} (SD £{summary['placebo_sd']:,.0f}), "
        "close to zero as it should be.")

with tab2:
    dec = result["deciles"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dec.decile + 1, y=dec.cate_pred_mean,
                             mode="lines+markers", name="Mean predicted CATE"))
    fig.add_trace(go.Scatter(x=dec.decile + 1, y=dec.tau_true_mean,
                             mode="lines+markers", name="Mean true effect"))
    fig.add_trace(go.Scatter(x=dec.decile + 1, y=dec.aipw_mean,
                             mode="lines+markers", name="Mean AIPW score"))
    fig.add_hline(y=cost, line_dash="dash", line_color="#B91C1C",
                  annotation_text=f"Cost £{cost}")
    fig.update_layout(title="Predicted-effect deciles against true effects",
                      xaxis_title="Decile (1 is lowest predicted effect)",
                      yaxis_title="£ per customer", height=430)
    st.plotly_chart(fig, use_container_width=True)
    st.write(
        f"Predicted CATE correlates {summary['cate_correlation_test']:.2f} "
        "with the true individual effect on held-out customers. "
        f"Top decile true gain £{summary['top_decile_tau_true']:,.0f} "
        f"against £{summary['bottom_decile_tau_true']:,.0f} in the bottom "
        "decile. Predictions overshoot in level, so use them to rank "
        "customers, not as exact promises per customer.")

with tab3:
    shares = np.arange(0.05, 1.01, 0.05)
    rows = [policy_summary(test, float(s), cost_per_treated=cost)
            for s in shares]
    pol = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pol.share * 100, y=pol.true_net_per_customer,
                             mode="lines+markers", name="Model targeting (true net)"))
    fig.add_trace(go.Scatter(x=pol.share * 100,
                             y=pol.oracle_true_net_per_customer,
                             mode="lines+markers", name="Oracle ranking (true net)"))
    fig.add_trace(go.Scatter(x=pol.share * 100, y=pol.est_net_per_customer,
                             mode="lines+markers", name="Model targeting (estimated net)"))
    fig.add_hline(y=0, line_color="#B91C1C")
    fig.add_vline(x=share, line_dash="dot", line_color="#0F766E")
    fig.update_layout(title=f"Net benefit by targeted share at £{cost} per treated customer",
                      xaxis_title="Share targeted (%)",
                      yaxis_title="£ per customer in full population", height=430)
    st.plotly_chart(fig, use_container_width=True)
    best = pol.loc[pol.true_net_per_customer.idxmax()]
    st.write(
        f"At £{cost} per treated customer, the best true net benefit in "
        f"this sweep is £{best.true_net_per_customer:,.0f} per customer "
        f"at a {best.share * 100:.0f}% targeted share. Move the sliders "
        "to see how quickly the case collapses as cost or coverage rises.")
    table = test.copy()
    if sector != "All sectors":
        table = table[table.sector == sector]
    cols = ["customer_id", "sector", "region", "employees",
            "monthly_shipments", "baseline_on_time_pct",
            "digital_readiness", "cate_pred", "tau_true"]
    st.subheader("Highest predicted-effect customers")
    st.dataframe(table.nlargest(15, "cate_pred")[cols].round(1),
                 use_container_width=True, hide_index=True)

st.caption(
    "Method in one line: cross-fitted doubly robust scores for the "
    "average effect, a DR-learner for who benefits, balance and "
    "overlap diagnostics, a shuffled-treatment placebo, and policy "
    "value checked against synthetic ground truth. Full detail, "
    "assumptions and limitations are in the README and STUDY-GUIDE.md.")
