"""Lab 3: k-anonymity, differential privacy and membership inference (synthetic data)."""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from data import make_data, FEATURES

r = np.random.default_rng(11)

# Part A: how many "anonymous" rows are unique on three ordinary columns?
n = 20000
people = pd.DataFrame({
    "pin": r.integers(560001, 560101, n),          # 100 PIN codes
    "birth_year": r.integers(1960, 2005, n),
    "birth_day": r.integers(1, 366, n),
    "gender": r.choice(["F", "M"], n),
})

def report(df, cols, label):
    size = df.groupby(cols)[cols[0]].transform("size")
    print(f"{label:34s} unique rows: {(size == 1).mean():6.1%}   rows in groups under 5: {(size < 5).mean():6.1%}")

print("A. Re-identification risk after names are removed")
report(people, ["pin", "birth_year", "birth_day", "gender"], "PIN + full birth date + gender")
report(people, ["pin", "birth_year", "gender"], "PIN + birth year + gender")
people["area"] = (people.pin - 560001) // 10
people["age_band"] = (people.birth_year // 5) * 5
report(people, ["area", "age_band", "gender"], "area + 5-year band + gender")

# Part B: differential privacy on a count (Laplace mechanism, sensitivity 1)
print("\nB. Noisy count, true value = 40 (1000 releases each)")
for eps in (0.1, 0.5, 1.0, 5.0):
    noisy = 40 + r.laplace(0, 1 / eps, 1000)
    print(f"epsilon {eps:4}: typical error {np.median(np.abs(noisy - 40)):5.2f}")
same = 40 + r.laplace(0, 1.0, (10000, 100))
print(f"averaging 100 repeat answers at epsilon 1: typical error {np.median(np.abs(same.mean(axis=1) - 40)):.2f}")

# Part C: membership inference. Can an attacker tell who was in training?
print("\nC. Membership inference by confidence (0.50 = coin toss)")
d = make_data(n=8000)
members, outsiders = train_test_split(d, test_size=0.5, random_state=1)
for name, kw in (("overfitted forest", dict(min_samples_leaf=1)),
                 ("restrained forest", dict(min_samples_leaf=100))):
    m = RandomForestClassifier(n_estimators=200, random_state=0, **kw).fit(members[FEATURES], members.label)
    def conf(df):
        return m.predict_proba(df[FEATURES])[np.arange(len(df)), df.label]
    auc = roc_auc_score(np.r_[np.ones(len(members)), np.zeros(len(outsiders))],
                        np.r_[conf(members), conf(outsiders)])
    print(f"{name}: train acc {m.score(members[FEATURES], members.label):.3f}  "
          f"test acc {m.score(outsiders[FEATURES], outsiders.label):.3f}  attack AUC {auc:.3f}")
