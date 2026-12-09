"""Lab 1: bias testing. Run: python lab1_fairness.py"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from data import FEATURES, make_data

def report(name, d, approve, truth="label"):
    print(f"\n== {name} (truth = {truth})")
    rows = {}
    for g in ["A", "B"]:
        m = (d["group"] == g).to_numpy()
        y = d[truth].to_numpy()[m]
        p = approve[m]
        rows[g] = dict(approval=p.mean(), tpr=p[y == 1].mean(), fpr=p[y == 0].mean(),
                       precision=y[p == 1].mean())
        print(g, "n=%d" % m.sum(), " ".join(f"{k}={v:.3f}" for k, v in rows[g].items()))
    print("approval ratio B/A = %.3f" % (rows["B"]["approval"] / rows["A"]["approval"]))
    print("equal opportunity gap (TPR A-B) = %.3f" % (rows["A"]["tpr"] - rows["B"]["tpr"]))

df = make_data()
train, test = train_test_split(df, test_size=0.4, random_state=1)
for name, feats in [("all features", FEATURES), ("pin_cluster removed", FEATURES[:-1])]:
    model = GradientBoostingClassifier(random_state=0).fit(train[feats], train["label"])
    score = model.predict_proba(test[feats])[:, 1]
    approve = (score >= 0.5).astype(int)
    report(name, test, approve)
    report(name, test, approve, truth="repaid_true")

# Counterfactual test: flip only the proxy and count changed decisions
model = GradientBoostingClassifier(random_state=0).fit(train[FEATURES], train["label"])
flipped = test[FEATURES].copy()
flipped["pin_cluster"] = 1 - flipped["pin_cluster"]
changed = (model.predict(test[FEATURES]) != model.predict(flipped)).mean()
print("\nCounterfactual: decisions changed by flipping pin_cluster = %.2f%%" % (100 * changed))
refused = model.predict(test[FEATURES]) == 0
print("Refusals that become approvals when pin_cluster is flipped = %.1f%%" % (100 * model.predict(flipped)[refused].mean()))

# How much of the gap is label bias? Only possible because this data is synthetic.
print("\nBase rates")
for g in ["A", "B"]:
    s = df[df["group"] == g]
    print(g, "recorded=%.3f true=%.3f" % (s["label"].mean(), s["repaid_true"].mean()))
for name, feats in [("all features", FEATURES), ("pin_cluster removed", FEATURES[:-1])]:
    m = GradientBoostingClassifier(random_state=0).fit(train[feats], train["repaid_true"])
    report(name + ", trained on TRUE outcomes", test, (m.predict_proba(test[feats])[:, 1] >= 0.5).astype(int), truth="repaid_true")
