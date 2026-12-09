"""Lab 8: how much of a model can a caller copy, given what the API returns?"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from data import make_data, FEATURES

train, test = train_test_split(make_data(), test_size=0.4, random_state=1)
X, X_test = train[FEATURES].values, test[FEATURES].values
low, high = np.array([12, 550, 0, 0, 0]), np.array([110, 880, 30, 20, 1])

def probes(n, seed=3):             # the attacker invents plausible applicants
    Q = np.random.default_rng(seed).uniform(low, high, (n, 5))
    Q[:, 4] = Q[:, 4].round()
    return Q

# Victim 1: a scorecard-like logistic regression that returns reasons
lr = LogisticRegression(max_iter=10000).fit(X, train.label)
mean = X.mean(axis=0)
def api_reasons(Q, decimals=None):
    phi = lr.coef_[0] * (Q - mean)             # per-feature contribution to log-odds
    p = lr.predict_proba(Q)[:, 1]
    if decimals is not None:
        phi, p = phi.round(decimals), p.round(decimals)
    return p, phi

def agreement(predict):
    return (predict(X_test) == lr.predict(X_test)).mean()

print("A. Logistic model. Share of test decisions the copy reproduces")
q = np.array([[40, 700, 5, 3, 0], [60, 750, 10, 8, 1]], dtype=float)
p, phi = api_reasons(q)
coef = (phi[1] - phi[0]) / (q[1] - q[0])
bias = np.log(p[0] / (1 - p[0])) - coef @ q[0]
print(f"   2 queries with exact score and contributions : {agreement(lambda Z: (Z @ coef + bias > 0).astype(int)):.2%}")

for n in (20, 200):
    Q = probes(n); p, phi = api_reasons(Q, decimals=1)
    coef_r = np.array([np.polyfit(Q[:, i], phi[:, i], 1)[0] for i in range(5)])
    p = np.clip(p, 0.05, 0.95)
    bias_r = np.median(np.log(p / (1 - p)) - Q @ coef_r)
    print(f"   {n:3d} queries, everything rounded to 1 decimal : {agreement(lambda Z: (Z @ coef_r + bias_r > 0).astype(int)):.2%}")

for n in (20, 200, 2000):
    Q = probes(n)
    copy = LogisticRegression(max_iter=10000).fit(Q, lr.predict(Q))
    print(f"   {n:4d} queries, yes/no answers only            : {agreement(copy.predict):.2%}")

# Victim 2: gradient boosting. Do scores give away more than yes/no?
gb = GradientBoostingClassifier(random_state=0).fit(X, train.label)
truth = gb.predict(X_test)
print("\nB. Boosted-tree model, copied with another boosted-tree model")
print("   queries   yes/no only   with probability")
for n in (100, 500, 2000, 10000):
    Q = probes(n)
    a = GradientBoostingClassifier(random_state=0).fit(Q, gb.predict(Q))
    b = GradientBoostingRegressor(random_state=0).fit(Q, gb.predict_proba(Q)[:, 1])
    print(f"   {n:6d}     {(a.predict(X_test) == truth).mean():8.2%}      {((b.predict(X_test) >= 0.5) == truth).mean():8.2%}")
