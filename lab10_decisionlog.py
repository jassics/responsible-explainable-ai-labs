"""Lab 10: a tamper-evident decision log that can replay a decision (Chapter 16)."""
import hashlib, json, pickle
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from data import make_data, FEATURES

train, test = train_test_split(make_data(), test_size=0.4, random_state=1)
model = GradientBoostingClassifier(random_state=0).fit(train[FEATURES], train.label)
MODEL_HASH = hashlib.sha256(pickle.dumps(model)).hexdigest()[:16]

def digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()

def append(log, app_id, row):
    p = float(model.predict_proba(row[FEATURES])[0, 1])
    record = {"id": app_id, "model": MODEL_HASH, "threshold": 0.5,
              "inputs": {k: float(row[k].iloc[0]) for k in FEATURES},
              "score": round(p, 6), "decision": "approve" if p >= 0.5 else "refuse",
              "prev": log[-1]["hash"] if log else "0" * 64}
    record["hash"] = digest(record)
    log.append(record)

def verify(log):
    prev = "0" * 64
    for i, r in enumerate(log):
        body = {k: v for k, v in r.items() if k != "hash"}
        if r["prev"] != prev or digest(body) != r["hash"]:
            return f"broken at record {i}"
        prev = r["hash"]
    return "chain intact"

def replay(r):
    import pandas as pd
    p = float(model.predict_proba(pd.DataFrame([r["inputs"]])[FEATURES])[0, 1])
    decision = "approve" if p >= r["threshold"] else "refuse"
    return (abs(p - r["score"]) < 1e-6 and r["model"] == MODEL_HASH
            and r["decision"] == decision)

log = []
for i in range(5):
    append(log, f"APP-{i:03d}", test.iloc[[i]])
print("1.", verify(log), "| replay of all records:", all(replay(r) for r in log))

original = log[2]["decision"]
log[2]["decision"] = "approve" if original == "refuse" else "refuse"
print("2. someone edits one decision ->", verify(log))

log[2]["hash"] = digest({k: v for k, v in log[2].items() if k != "hash"})
print("3. they also recompute its hash ->", verify(log))

for j in range(2, len(log)):          # an insider rewrites everything after it
    log[j]["prev"] = log[j - 1]["hash"]
    log[j]["hash"] = digest({k: v for k, v in log[j].items() if k != "hash"})
print("4. they rewrite the rest of the chain ->", verify(log))
