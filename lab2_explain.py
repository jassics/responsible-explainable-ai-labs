"""Lab 2: SHAP, LIME, stability and a counterfactual. Run: python lab2_explain.py"""
import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from data import FEATURES, make_data

df = make_data()
train, test = train_test_split(df, test_size=0.4, random_state=1)
Xtr, Xte = train[FEATURES], test[FEATURES]
model = GradientBoostingClassifier(random_state=0).fit(Xtr, train["label"])
proba = model.predict_proba(Xte)[:, 1]
# A borderline rejection is the interesting case
i = int(np.argmin(np.where(proba < 0.5, 0.5 - proba, 9)))
x = Xte.iloc[[i]]
print("applicant:", {k: round(float(v), 1) for k, v in x.iloc[0].items()})
print("approval probability: %.3f" % proba[i])

ex = shap.TreeExplainer(model)
sv = ex.shap_values(x)[0]
base = float(np.ravel(ex.expected_value)[0])
print("\nSHAP (log-odds units), base = %.3f" % base)
for f, v in sorted(zip(FEATURES, sv), key=lambda t: -abs(t[1])):
    print(f"  {f:16s} {v:+.3f}")
print("  base + sum = %.3f, model log-odds = %.3f" % (base + sv.sum(), model.decision_function(x)[0]))

def predict(a):
    import pandas as pd
    return model.predict_proba(pd.DataFrame(a, columns=FEATURES))

def lime_run(seed, samples):
    le = LimeTabularExplainer(Xtr.to_numpy(), feature_names=FEATURES, class_names=["reject", "approve"],
                              categorical_features=[FEATURES.index("pin_cluster")],
                              discretize_continuous=False, random_state=seed)
    e = le.explain_instance(x.to_numpy()[0], predict, num_features=5, num_samples=samples)
    return {FEATURES[j]: w for j, w in e.as_map()[1]}

for samples in (500, 5000):
    runs = [lime_run(s, samples) for s in range(20)]
    print(f"\nLIME over 20 seeds, num_samples={samples}")
    for f in FEATURES:
        w = np.array([r[f] for r in runs])
        print(f"  {f:16s} mean={w.mean():+.4f} std={w.std():.4f} min={w.min():+.4f} max={w.max():+.4f}")
    tops = [max(r, key=lambda k: abs(r[k])) for r in runs]
    print("  top feature across seeds:", {t: tops.count(t) for t in set(tops)})

# Correlated features: add a near-copy of income and watch the credit split
tr2, te2 = Xtr.copy(), x.copy()
rng = np.random.default_rng(0)
tr2["declared_income_k"] = tr2["income_k"] + rng.normal(0, 1, len(tr2))
te2["declared_income_k"] = te2["income_k"]
m2 = GradientBoostingClassifier(random_state=0).fit(tr2, train["label"])
sv2 = shap.TreeExplainer(m2).shap_values(te2)[0]
print("\nWith a near-duplicate income column:")
for f, v in zip(tr2.columns, sv2):
    print(f"  {f:18s} {v:+.3f}")

# Counterfactual: smallest single-feature change that flips the decision
print("\nSingle-feature counterfactuals")
for f, step, limit in [("income_k", 0.5, 100), ("bureau_score", 1, 200), ("existing_emi_k", -0.5, 100)]:
    for k in range(1, int(limit / abs(step)) + 1):
        c = x.copy()
        c[f] = c[f] + k * step
        if c[f].iloc[0] < 0:
            print(f"  {f}: no flip before reaching zero"); break
        if model.predict_proba(c)[0, 1] >= 0.5:
            print(f"  {f}: {float(x[f].iloc[0]):.1f} -> {float(c[f].iloc[0]):.1f} (p={model.predict_proba(c)[0,1]:.3f})"); break
    else:
        print(f"  {f}: no flip within range")
# Does the change still work if the applicant does even better?
import pandas as pd
print("\nDoes it hold? Lowest value from which approval stays (130 steps checked)")
for f, step in [("income_k", 0.5), ("bureau_score", 1)]:
    grid = pd.concat([x] * 130, ignore_index=True)
    grid[f] = x[f].iloc[0] + step * np.arange(1, 131)
    ok = model.predict_proba(grid)[:, 1] >= 0.5
    holds = np.logical_and.accumulate(ok[::-1])[::-1]     # approved here and at every later step
    lost = (~ok[ok.argmax():]).sum()
    print(f"  {f}: stays approved from {grid[f].iloc[holds.argmax()]:.1f}; refused again at {lost} higher values")

c = x.copy(); c["pin_cluster"] = 1 - c["pin_cluster"]
print("  pin_cluster flipped -> p=%.3f" % model.predict_proba(c)[0, 1])
