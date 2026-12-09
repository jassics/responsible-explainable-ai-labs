"""Lab 6: drift. Population Stability Index (PSI) and the problem of late labels."""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from data import make_data, FEATURES

train, test = train_test_split(make_data(), test_size=0.4, random_state=1)
m = GradientBoostingClassifier(random_state=0).fit(train[FEATURES], train.label)

def psi(base, now, bins=10):
    cuts = np.quantile(base, np.linspace(0, 1, bins + 1))[1:-1]
    e = np.bincount(np.searchsorted(cuts, base), minlength=bins) / len(base)
    a = np.bincount(np.searchsorted(cuts, now), minlength=bins) / len(now)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))

def world(kind, seed=99):
    d = make_data(n=8000, seed=seed)
    r = np.random.default_rng(5)
    if kind == "incomes fall 15%":
        d["income_k"] *= 0.85
    if kind == "behaviour changes":              # same applicants, outcomes shift
        hit = (d.existing_emi_k > 13) & (r.random(len(d)) < 0.45)
        d.loc[hit, "repaid_true"] = 0
    return d

base_p = m.predict_proba(train[FEATURES])[:, 1]
print(f"{'scenario':20s} {'PSI income':>10s} {'PSI score':>9s} {'approval':>9s} {'AUC (late)':>10s}")
for kind in ("normal month", "incomes fall 15%", "behaviour changes"):
    d = world(kind)
    p = m.predict_proba(d[FEATURES])[:, 1]
    print(f"{kind:20s} {psi(train.income_k, d.income_k):10.3f} {psi(base_p, p):9.3f} "
          f"{(p >= 0.5).mean():9.1%} {roc_auc_score(d.repaid_true, p):10.3f}")
    ok = p >= 0.5
    print(f"   approved A {ok[d.group == 'A'].mean():.1%}, B {ok[d.group == 'B'].mean():.1%}; "
          f"approved who did not repay {1 - d.repaid_true[ok].mean():.1%}")
