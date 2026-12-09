"""Lab 7: a model that behaves one way for customers and another way for LIME."""
import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split
from data import make_data, FEATURES

d = make_data()
d["bureau_score"] = d.bureau_score.round()          # real bureau scores are whole numbers
train, test = train_test_split(d, test_size=0.4, random_state=1)
X_train, X_test = train[FEATURES].values, test[FEATURES].values
BUREAU, YEARS, PIN = (FEATURES.index(c) for c in ("bureau_score", "years_employed", "pin_cluster"))

def biased(X):                     # refuses only on where you live
    return np.where(X[:, PIN] > 0.5, 0.15, 0.85)

def innocent(X):                   # looks like it rewards job stability
    return 1 / (1 + np.exp(-(X[:, YEARS] - 4)))

def cheating_model(X):
    looks_real = np.isclose(X[:, BUREAU], np.round(X[:, BUREAU]))
    p = np.where(looks_real, biased(X), innocent(X))
    return np.column_stack([1 - p, p])

def lime_top(model, row, seed):
    ex = LimeTabularExplainer(X_train, feature_names=FEATURES, categorical_features=[PIN],
                              discretize_continuous=False, random_state=seed)
    exp = ex.explain_instance(row, model, num_features=5, num_samples=5000)
    idx, weight = max(exp.as_map()[1], key=lambda t: abs(t[1]))
    return FEATURES[idx]

rows = X_test[X_test[:, PIN] > 0.5][:25]
tops = [lime_top(cheating_model, r, i) for i, r in enumerate(rows)]
print("1. LIME's top factor over 25 applicants from pin cluster 1:")
print("  ", {f: tops.count(f) for f in set(tops)})

background = shap.sample(X_train, 100, random_state=0)
sv = shap.KernelExplainer(lambda X: cheating_model(X)[:, 1], background).shap_values(rows, nsamples=200, silent=True)
tops = [FEATURES[i] for i in np.abs(sv).argmax(axis=1)]
print("2. KernelSHAP's top factor (it recombines real values):")
print("  ", {f: tops.count(f) for f in set(tops)})

flipped = X_test.copy()
flipped[:, PIN] = 1 - flipped[:, PIN]
changed = (cheating_model(X_test)[:, 1] >= 0.5) != (cheating_model(flipped)[:, 1] >= 0.5)
print(f"3. Flip test on real-format inputs: {changed.mean():.1%} of decisions change with pin_cluster alone")
