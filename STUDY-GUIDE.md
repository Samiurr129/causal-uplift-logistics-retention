# Study guide: causal uplift targeting

For Samiur Rahman. Shortest summary first. Then plain words step by
step. Then maths by hand. Then shortest syntax. Then interview
questions from this project. You must be able to explain every part
without notes.

## 1. Shortest memorisable summary

Repeat this pattern until it sticks.

- Naive comparison lies when treatment is not random.
- Propensity e(x) is the chance of treatment given covariates.
- Outcome models mu0 and mu1 predict margin without and with treatment.
- IPW reweights so treated and control look alike.
- AIPW combines both. It is right if either model is right.
- DR-learner learns who benefits from pseudo-outcomes.
- Rank by predicted effect. Treat only where gain beats cost.
- Check balance, overlap and placebo before believing anything.

One line version. Adjust for who got treated, estimate who gains,
target narrowly, verify against diagnostics.

## 2. The story in plain words

Step 1. Bigger and busier customers got the programme more often.
So treated customers look richer even before the programme helps.
Naive gap £399. True effect £182. The rest is confounding.

Step 2. Propensity asks, for customers like this, how likely was
the offer? If a treated customer had only a 20% chance, they stand
in for five similar customers. That is IPW weighting.

Step 3. Outcome models ask, what margin do we expect with and
without the programme for this customer type? The difference is
regression adjustment.

Step 4. AIPW starts with the outcome model difference, then adds a
weighted correction for where the model was wrong. Two chances to
be right. That is doubly robust.

Step 5. The AIPW score for each customer is a noisy personal effect
estimate, called a pseudo-outcome. Regress it on covariates and
you get the DR-learner. It predicts CATE, the effect for customers
like this one.

Step 6. Sort customers by predicted CATE. Price each targeting
share at £450 per treated customer. Top 10% pays. Everyone loses.

## 3. Maths by hand first

Do these with pen and paper before touching code.

### IPW weight

Treated customer, e = 0.25. Weight = 1 / 0.25 = 4.
Control customer, e = 0.25. Weight = 1 / 0.75 = 1.33.
Rare arm members count more. That rebuilds a fair comparison.

### AIPW score for one customer

Formula. Score = (mu1 - mu0) + T(Y - mu1)/e - (1 - T)(Y - mu0)/(1 - e)

Treated example. mu1 = 2600, mu0 = 2400, Y = 2900, e = 0.5, T = 1.
Score = 200 + 1 x (2900 - 2600) / 0.5 - 0 = 200 + 600 = 800.
The model said plus 200. Reality beat the model by 300, doubled
because this customer represents two like themselves.

Control example. mu1 = 2600, mu0 = 2400, Y = 2200, e = 0.5, T = 0.
Score = 200 - (2200 - 2400) / 0.5 = 200 + 400 = 600.
Margin came in below the control prediction, which suggests the
programme would have helped more.

Average all scores. That average is the AIPW estimate, £181 here.
Its standard error is the score standard deviation over root n.

### Standardised mean difference

SMD = (mean treated - mean control) / pooled standard deviation.
Below 0.1 is the usual balance target. Here baseline on-time
percentage starts at 0.456 and falls to 0.084 after weighting.

### Policy net benefit

Net per customer = (sum of true gains for targeted - 450 x number
targeted) / all customers.
Top 15% here means 270 of 1,800 targeted, mean true gain £501.
Net = (270 x 501 - 270 x 450) / 1800 = about plus £8. Matches the
report. Always know which denominator a per customer number uses.

## 4. Shortest syntax worth memorising

```python
# Propensity
e = LogisticRegression(max_iter=1000).fit(X, t).predict_proba(X)[:, 1]

# Outcome models, one per arm
mu1 = HistGradientBoostingRegressor().fit(X[t == 1], y[t == 1]).predict(X)
mu0 = HistGradientBoostingRegressor().fit(X[t == 0], y[t == 0]).predict(X)

# AIPW pseudo-outcome, the heart of the project
score = (mu1 - mu0) + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
ate = score.mean()

# DR-learner
cate_model = HistGradientBoostingRegressor().fit(X, score)
cate = cate_model.predict(X_new)

# Targeting
top = df.nlargest(k, "cate")
```

Cross-fitting in one idea. Split train into 5 folds. Fit nuisance
models on 4 folds. Score the held-out fold. Every pseudo-outcome
comes from models that never saw that customer. This stops the
learner memorising its own noise.

## 5. Numbers you must be able to quote

- 6,000 customers, 31.9% treated, seed 42.
- Naive £399. True £182. AIPW £181, CI £89 to £272.
- Regression adjustment £204. IPW £234.
- Balance 0.456 down to 0.084. Propensity AUC 0.674.
- CATE correlation 0.70. Top decile true £554. Bottom about £0.
- Treat-all minus £268. Top 10% plus £10. Oracle top 15% plus £25.
- Placebo minus £8, SD £37. Outcome R2 0.42, MAE £692.

## 6. Interview questions with model answers

**Why not just compare treated and control averages?**
Because assignment was confounded. Larger, busier customers with
more service problems were offered the programme. The naive gap is
£399 against a true £182, so selection explains most of it.

**What does doubly robust mean?**
AIPW stays consistent if either the propensity model or the
outcome models are correct. It does not need both. It still needs
no unmeasured confounding and overlap.

**Why cross-fitting?**
Pseudo-outcomes built from models trained on the same customers
carry overfit noise into the DR-learner. Cross-fitting scores each
fold with models trained elsewhere, which keeps the second stage
honest.

**How do you know the CATE ranking works if individual effects are
never observed in real data?**
Here the data are synthetic, so true effects are known and the
ranking correlates 0.70 with truth, with decile true gains rising
from about £0 to £554. In real data I would use AIPW scores by
decile and an uplift curve instead, and say so plainly.

**Predicted CATE overshoots. Is the model broken?**
No. Ranking and level are different jobs. Top decile predicted
£688 against true £554, so levels are optimistic at the extreme.
I use predictions to rank, and AIPW policy estimates to price.

**What would you do before real rollout?**
A randomised pilot on the top ranked segment, pre-registered cost
and margin definitions, and a check for unmeasured confounding
through the account managers who made offer decisions.

**Why is the confidence interval so wide?**
Margin noise is large. Outcome MAE is £692 against an effect of
£182. The interval £89 to £272 is the honest precision at this
sample size.

## 7. Practise checklist

- [ ] Explain confounding using the £399 against £182 gap.
- [ ] Do one IPW weight and one AIPW score by hand.
- [ ] State the three identification assumptions without notes.
- [ ] Explain cross-fitting in two sentences.
- [ ] Quote the policy numbers and the denominator rule.
- [ ] Say why CATE ranks but does not promise exact pounds.
- [ ] Run `python main.py` and find each number in `outputs/`.
- [ ] Move both demo sliders and predict the direction first.
- [ ] Name one thing the placebo check cannot prove.
