"""Interpretable models against a black box, and a surrogate tree (Chapter 10)."""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from data import make_data, FEATURES
train, test = train_test_split(make_data(), test_size=0.4, random_state=1)
for name, m in [("logistic regression", LogisticRegression(max_iter=10000)),
                ("decision tree depth 3", DecisionTreeClassifier(max_depth=3, random_state=0)),
                ("boosted trees", GradientBoostingClassifier(random_state=0))]:
    m.fit(train[FEATURES], train.label)
    p = m.predict_proba(test[FEATURES])[:, 1]
    print(f"{name:24s} AUC {roc_auc_score(test.label, p):.3f}  accuracy {((p>=.5)==test.label).mean():.3f}")
    if name == "logistic regression":
        print({f: round(float(c), 4) for f, c in zip(FEATURES, m.coef_[0])}, round(float(m.intercept_[0]), 3))
gb = GradientBoostingClassifier(random_state=0).fit(train[FEATURES], train.label)
s = DecisionTreeClassifier(max_depth=3, random_state=0).fit(train[FEATURES], gb.predict(train[FEATURES]))
print(f"surrogate tree fidelity to boosted model: {(s.predict(test[FEATURES]) == gb.predict(test[FEATURES])).mean():.3f}")

# Case Study 3: drop the proxy from the readable model, then measure again
cols = [f for f in FEATURES if f != "pin_cluster"]
lr = LogisticRegression(max_iter=10000).fit(train[cols], train.label)
p = lr.predict_proba(test[cols])[:, 1]
ok = p >= 0.5
A, B = (test.group == "A").values, (test.group == "B").values
good = (test.label == 1).values
bb = gb.predict_proba(test[FEATURES])[:, 1]
x = test[(bb < 0.5)].iloc[[(0.5 - bb[bb < 0.5]).argmin()]]       # the Lab 2 applicant
print(f"logistic without PIN     AUC {roc_auc_score(test.label, p):.3f}  accuracy {(ok == test.label).mean():.3f}")
print(f"  approval ratio B/A {ok[B].mean() / ok[A].mean():.3f}  TPR gap {ok[A & good].mean() - ok[B & good].mean():.3f}")
print(f"  Lab 2 applicant now scores {lr.predict_proba(x[cols])[0, 1]:.3f}")
