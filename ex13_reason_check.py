"""Chapter 13 exercise: does improving the named factor raise the score?"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from data import FEATURES, make_data

train, test = train_test_split(make_data(), test_size=0.4, random_state=1)
model = GradientBoostingClassifier(random_state=0).fit(train[FEATURES], train.label)
p = model.predict_proba(test[FEATURES])[:, 1]
row = test[FEATURES].iloc[[int(np.argmin(np.where(p < 0.5, 0.5 - p, 9)))]]   # the Lab 2 applicant

def check_reason(model, row, reason_feature, better_value):
    before = model.predict_proba(row)[0, 1]
    changed = row.copy()
    changed[reason_feature] = better_value
    after = model.predict_proba(changed)[0, 1]
    return after > before

for income in (15, 20, 22, 30):
    print(f"income raised to {income}: score went up? {check_reason(model, row, 'income_k', income)}")
