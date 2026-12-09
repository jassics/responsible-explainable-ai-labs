"""Lab 12: build an audit evidence pack and check it. Run: python lab12_evidence.py"""
import csv, hashlib, hmac, json, tempfile
from datetime import date, timedelta
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from data import FEATURES, make_data

TODAY = date(2026, 12, 9)                       # fixed so the output repeats
KEY = b"demo-key-held-by-the-audit-team"        # in real life: a key the builders cannot use
IN_SCOPE = ["C01", "C06", "C07", "C10", "C12", "C14"]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(folder, name, days_old, result, detail):
    when = (TODAY - timedelta(days=days_old)).isoformat()
    body = {"date": when, "result": result, "detail": detail}
    (folder / name).write_text(json.dumps(body, indent=1, sort_keys=True))

def seal(folder):
    files = {p.name: sha(p) for p in sorted(folder.glob("*.json")) if p.name != "manifest.json"}
    mac = hmac.new(KEY, json.dumps(files, sort_keys=True).encode(), "sha256").hexdigest()
    (folder / "manifest.json").write_text(json.dumps({"files": files, "mac": mac}, indent=1))

def check(folder, controls):
    m = json.loads((folder / "manifest.json").read_text())
    good = hmac.new(KEY, json.dumps(m["files"], sort_keys=True).encode(), "sha256").hexdigest()
    if not hmac.compare_digest(good, m["mac"]):
        print("manifest signature: BROKEN. Trust no result in this pack.")
        return
    print("manifest signature: ok")
    for c in controls:
        path = folder / c["evidence"]
        if not path.exists():
            status = "MISSING"
        elif m["files"].get(path.name) != sha(path):
            status = "CHANGED after sealing"
        else:
            e = json.loads(path.read_text())
            age = (TODAY - date.fromisoformat(e["date"])).days
            if age < 0:
                status = "DATED IN THE FUTURE"
            elif age > int(c["max_age_days"]):
                status = f"STALE ({age} days, limit {c['max_age_days']})"
            else:
                status = e["result"].upper()
        print(f"  {c['id']}  {c['control']:36s} {status}")

# 1. Produce evidence. Two files are computed here; the rest stand in for other tools.
cols = [f for f in FEATURES if f != "pin_cluster"]
train, test = train_test_split(make_data(), test_size=0.4, random_state=1)
model = LogisticRegression(max_iter=10000).fit(train[cols], train.label)
ok = model.predict_proba(test[cols])[:, 1] >= 0.5
a, b = (test.group == "A").to_numpy(), (test.group == "B").to_numpy()
accuracy, ratio = (ok == test.label).mean(), ok[b].mean() / ok[a].mean()

folder = Path(tempfile.mkdtemp())
write(folder, "inventory.json", 20, "pass", {"owner": "retail-credit", "tier": "high"})
write(folder, "validation.json", 40, "pass" if accuracy >= 0.70 else "fail",
      {"accuracy": round(float(accuracy), 3), "limit": 0.70})
okn, r = ok.astype(float), np.random.default_rng(0)
draws = [okn[i][b[i]].mean() / okn[i][a[i]].mean()
         for i in (r.integers(0, len(okn), len(okn)) for _ in range(2000))]
low, high = np.percentile(draws, [2.5, 97.5])               # the Lab 11 rule
verdict = "pass" if low >= 0.80 else "fail" if high < 0.80 else "unsure"
write(folder, "fairness.json", 12, verdict, {"approval_ratio": round(float(ratio), 3),
      "interval": [round(float(low), 3), round(float(high), 3)], "limit": 0.80})
write(folder, "redteam.json", 130, "pass", {"cases": 120, "failures": 0})
write(folder, "logcheck.json", 5, "pass", {"records_replayed": 500, "mismatches": 0})
seal(folder)                                    # no kill switch drill was ever recorded

with open(Path(__file__).with_name("controls.csv")) as f:
    controls = [c for c in csv.DictReader(f) if c["id"] in IN_SCOPE]

print("1. First look at the pack")
check(folder, controls)

# 2. Someone "fixes" the failing result just before the audit
f = folder / "fairness.json"
f.write_text(f.read_text().replace('"unsure"', '"pass"'))
print("\n2. After a quiet edit")
check(folder, controls)

# 3. The same person also rewrites the manifest hash, but has no key
m = json.loads((folder / "manifest.json").read_text())
m["files"]["fairness.json"] = sha(f)
(folder / "manifest.json").write_text(json.dumps(m, indent=1))
print("\n3. After editing the manifest too")
check(folder, controls)
