"""Lab 5: confidence thresholds. Who gets sent to a human, and at what cost?"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from data import make_data, FEATURES

train, test = train_test_split(make_data(), test_size=0.4, random_state=1)
m = GradientBoostingClassifier(random_state=0).fit(train[FEATURES], train.label)
p = m.predict_proba(test[FEATURES])[:, 1]
decision = (p >= 0.5).astype(int)
wrong = decision != test.repaid_true.values      # judged against what really happens
A, B = (test.group == "A").values, (test.group == "B").values

print(f"{len(test)} applications")
print("band        to human  of A    of B    error in auto-decided")
for half in (0.0, 0.05, 0.10, 0.20, 0.30):
    human = np.abs(p - 0.5) < half
    print(f"0.50+/-{half:4.2f}  {human.mean():7.1%} {human[A].mean():6.1%} {human[B].mean():6.1%}   {wrong[~human].mean():6.1%}")

for name, k in (("A", A), ("B", B)):
    print(f"group {name}: average score {p[k].mean():.2f}, really repaid {test.repaid_true.values[k].mean():.2f}")
