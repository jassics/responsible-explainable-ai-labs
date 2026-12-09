"""Lab 11: can you trust a pass or a fail? Run: python lab11_thresholds.py"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from data import FEATURES, make_data

cols = [f for f in FEATURES if f != "pin_cluster"]
train, test = train_test_split(make_data(), test_size=0.4, random_state=1)
model = LogisticRegression(max_iter=10000).fit(train[cols], train.label)

ok = (model.predict_proba(test[cols])[:, 1] >= 0.5).astype(int)
isb = (test.group == "B").to_numpy()
good = (test.label == 1).to_numpy()

def metrics(i):
    """Approval ratio B/A and true positive rate gap A-B for the rows in i."""
    o, b, g = ok[i], isb[i], good[i]
    return o[b].mean() / o[~b].mean(), o[~b & g].mean() - o[b & g].mean()

def interval(n, seed=0, rounds=2000):
    """95% bootstrap intervals for a test set of n applicants."""
    r = np.random.default_rng(seed)
    base = r.choice(len(ok), size=n, replace=False)
    draws = np.array([metrics(r.choice(base, size=n)) for _ in range(rounds)])
    return metrics(base), np.percentile(draws, [2.5, 97.5], axis=0)

def verdict(low, high, limit, higher_is_better):
    if higher_is_better:
        return "PASS" if low >= limit else "FAIL" if high < limit else "UNSURE"
    return "PASS" if high <= limit else "FAIL" if low > limit else "UNSURE"

print("A. Same model, different test set sizes")
print("   limits: ratio at least 0.80, TPR gap at most 0.10")
for n in [200, 1000, 4000, len(ok)]:
    (ratio, gap), ((r_lo, g_lo), (r_hi, g_hi)) = interval(n)
    print(f"n={n:5d}  ratio {ratio:.3f} [{r_lo:.3f}, {r_hi:.3f}] {verdict(r_lo, r_hi, 0.80, True):6s}"
          f"  gap {gap:+.3f} [{g_lo:+.3f}, {g_hi:+.3f}] {verdict(g_lo, g_hi, 0.10, False)}")

print("\nB. How often would a small test say PASS on the point value alone?")
r = np.random.default_rng(1)
for n in [200, 1000, 4000]:
    hits = np.mean([metrics(r.choice(len(ok), size=n))[0] >= 0.80 for _ in range(2000)])
    print(f"n={n:5d}  ratio looks 0.80 or better in {hits:.0%} of samples")

print("\nC. Red team: no failures seen. How bad could the true failure rate still be?")
for n in [30, 100, 300, 3000]:
    upper = 1 - 0.05 ** (1 / n)
    print(f"0 failures in {n:4d} independent tries -> up to {upper:.2%} (95% confidence)")

print("\nD. Checking many slices, each with a 5% false alarm chance")
for k in [1, 5, 20, 50]:
    print(f"{k:2d} slices -> chance of at least one false alarm {1 - 0.95 ** k:.0%}")
