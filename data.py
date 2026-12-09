"""Synthetic lending data. Invented for teaching; not real people or a real lender."""
import numpy as np
import pandas as pd

FEATURES = ["income_k", "bureau_score", "existing_emi_k", "years_employed", "pin_cluster"]

def make_data(n=20000, seed=7):
    r = np.random.default_rng(seed)
    group = r.choice(["A", "B"], size=n, p=[0.7, 0.3])
    b = (group == "B").astype(float)
    income = np.clip(r.normal(60 - 8 * b, 18, n), 12, None)
    bureau = np.clip(r.normal(720 - 15 * b, 55, n), 300, 900)
    emi = np.clip(r.normal(0.22 * income, 6, n), 0, None)
    years = np.clip(r.gamma(2.5, 2.0, n), 0, 35)
    # pin_cluster is a proxy: it mostly follows group membership
    pin = np.where(r.random(n) < 0.9, b, 1 - b)
    # True ability to repay does NOT depend on group or pin
    z = 0.045 * (income - 55) + 0.018 * (bureau - 710) - 0.09 * (emi - 12) + 0.10 * (years - 5) + 0.6
    repaid = (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    # Historical labels carry bias: some group B good borrowers were recorded as bad
    flip = (b == 1) & (repaid == 1) & (r.random(n) < 0.15)
    label = np.where(flip, 0, repaid)
    return pd.DataFrame({"income_k": income, "bureau_score": bureau, "existing_emi_k": emi,
                         "years_employed": years, "pin_cluster": pin, "group": group,
                         "label": label, "repaid_true": repaid})
