# Causal Uplift Targeting for Logistics Customer Retention

Does a proactive account support and route review programme cause
higher annual gross margin for SME logistics customers, and which
customers should get it first when the programme costs £450 per
customer? This project answers both questions with doubly robust
causal estimation and a DR-learner uplift model, checked against
known ground truth.

Built by Samiur Rahman, Doctoral Researcher at the University of
Gloucestershire, whose research covers supply chain management,
machine learning, explainable AI, hydrogen freight and Net Zero.

## Demo

The interactive Streamlit app refits the exact models and recomputes
targeting net benefit live as the targeted share and programme cost
move.

![Demo overview: KPI cards, estimator comparison and covariate balance](assets/demo-overview.png)

![Demo who benefits: predicted-effect deciles against true effects](assets/demo-who-benefits.png)

![Demo targeting policy: net benefit by targeted share](assets/demo-targeting.png)

Widening the targeted share from 15% step by step shows the net
benefit curve and KPI cards updating live:

![Animated demo: moving the targeted-share slider updates net benefit](assets/demo-targeting.gif)

### How to run the demo

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py               # regenerates outputs and figures
streamlit run streamlit_app.py
```

Then open the local URL Streamlit prints (usually
http://localhost:8501). The app is also deploy-ready for Streamlit
Community Cloud: `streamlit_app.py` sits at the repository root,
`requirements.txt` is pinned with compatible ranges, and
`.streamlit/config.toml` carries the theme. First load fits the
cross-fitted models and takes under a minute.

## Problem and business relevance

A logistics provider cannot give every SME customer a dedicated
account review. The programme costs real staff time, so two mistakes
are expensive. Rolling it out to everyone wastes money on customers
who would stay anyway. Judging it by a naive treated against control
comparison is also wrong, because larger and busier customers were
more likely to be offered the programme in the first place.

The decision is therefore a targeting decision. Estimate the causal
effect, estimate who benefits most, and treat only where the
expected gain beats the cost.

## Data

Synthetic data by design, generated in `src/data.py` with seed 42.
No real customer is represented. Synthetic data is a strength for a
methods project because the true individual effect is known for
every customer, so each estimator is checked against the truth
instead of only against another estimator.

- 6,000 SME logistics customers. 4,200 train and 1,800 held-out test.
- Treatment: proactive account support and route review programme.
  31.9% treated. Offer probability rises with firm size, shipment
  volume, support tickets and service problems, so assignment is
  confounded.
- Primary outcome: annual gross margin in pounds. Binary 12-month
  retention is recorded as a secondary outcome only, because a
  binary outcome is too noisy to learn who benefits.
- Covariates: employees, monthly shipments, baseline on-time
  percentage, average distance, contract months, support tickets,
  digital readiness, region and sector.
- True effect structure: the gain peaks for customers with fixable
  service problems, enough volume to matter and enough digital
  readiness to act on route reviews. Very small, already happy or
  very low readiness customers gain little.

## Approach

1. **Propensity model.** Logistic regression estimates the chance of
   being offered the programme from covariates. Overlap and balance
   are checked before any effect is trusted.
2. **Outcome models.** Separate gradient boosting regressors predict
   margin with and without the programme.
3. **Average effect, four ways.** Naive difference, regression
   adjustment, clipped inverse probability weighting (IPW) and
   augmented IPW (AIPW, doubly robust) are compared on the held-out
   test set against the known true average effect.
4. **Who benefits.** A DR-learner regresses cross-fitted doubly
   robust pseudo-outcomes on covariates to predict each customer
   effect (CATE). Ranking quality is checked by decile against true
   effects.
5. **Policy value.** Targeting the top 5% to 100% by predicted
   effect is priced at £450 per treated customer, with estimated
   net benefit, true net benefit and an oracle ranking side by side.
6. **Refutation.** Treatment labels are shuffled and the whole
   nuisance pipeline is refitted. A sound method should find about
   zero effect on shuffled treatment.

Identification rests on three assumptions. No unmeasured confounding
given the recorded covariates. Overlap, meaning every customer type
has a real chance of each arm. Consistency, meaning the programme
is the same intervention for everyone.

## Key findings (from the actual run, seed 42)

- **The naive comparison more than doubles the truth.** Treated
  customers show £399 higher margin than controls, but the true
  average effect on the test set is £182. Confounding, not the
  programme, explains most of the gap.
- **Doubly robust estimation lands on the truth.** AIPW estimates
  £181 (95% CI £89 to £272), against regression adjustment at £204
  and clipped IPW at £234. The interval is wide, so the honest
  claim is a positive effect in the low hundreds, not a precise
  £181.
- **Balance improves sharply after weighting.** The largest
  standardised mean difference falls from 0.456 (baseline on-time
  percentage) to 0.084 after IPW. Propensity scores range from
  0.077 to 0.943 with none outside 0.02 to 0.98, and propensity
  AUC is 0.674, so overlap is real but assignment is far from
  random.
- **Who benefits is learnable.** Predicted CATE correlates 0.70
  with the true individual effect on held-out customers (MAE
  £152). The top predicted decile truly gains £554 per customer on
  average. The bottom decile truly gains about £0. Predictions
  overshoot in level (top decile predicted £688 against true
  £554), so they should rank customers, not promise exact gains.
- **Treat-all loses money. Narrow targeting pays.** At £450 per
  treated customer, treating everyone nets minus £268 per customer
  in the full population. Targeting the top 10% by predicted
  effect nets plus £10 per customer (true), and the top 15% nets
  plus £8 (estimated plus £11). By the top 25% the true net is
  already negative at minus £7. An oracle that knew true effects
  would net plus £25 at the top 15%, so better ranking still has
  real headroom.
- **The placebo behaves.** With shuffled treatment labels and
  refitted models, the AIPW estimate averages minus £8 (SD £37
  over 8 shuffles), close to zero as it should be.
- **Outcome models are useful, not magic.** Held-out margin
  prediction reaches R2 0.42 with MAE £692. That residual noise is
  exactly why the average effect interval is wide and why CATE
  levels overshoot.

![Estimators against the known truth](figures/03_estimators_vs_truth.png)

![Covariate balance before and after weighting](figures/02_covariate_balance.png)

![Predicted-effect deciles against true effects](figures/04_cate_deciles.png)

![Policy net benefit by targeted share](figures/06_policy_net_benefit.png)

## Repository structure

```text
main.py                  entry point, writes outputs and figures
streamlit_app.py         interactive demo
src/data.py              synthetic data with known ground truth
src/causal.py            propensity, outcome, AIPW, DR-learner, policy
src/charts.py            six PNG figures from the actual run
tests/test_causal.py     ground truth, AIPW and policy tests
outputs/                 summary.json and CSV results from the run
figures/                 chart PNGs
assets/                  demo screenshots and GIF from the real app
STUDY-GUIDE.md           plain-words study guide with interview Q and A
```

## Limitations

- Synthetic data proves the method recovers a known effect under
  the stated assumptions. It does not prove any real programme
  works. Real deployment needs a randomised pilot or a credible
  natural experiment.
- No unmeasured confounding is assumed, not tested. If account
  managers offered the programme based on private knowledge not in
  the covariates, every estimator here is biased. The placebo check
  cannot detect that.
- CATE predictions rank well but overshoot in level, especially at
  the extremes. Budget decisions should use the AIPW policy
  estimates and the decile true-gain pattern, not individual
  predicted pounds.
- The £450 cost and margin values are stated assumptions for the
  decision analysis. The demo sliders exist so the conclusion can
  be stress-tested at other costs.
- One seed and one train-test split. The AIPW interval already
  shows the sampling uncertainty honestly.

## Licence

MIT. Author Samiur Rahman.
