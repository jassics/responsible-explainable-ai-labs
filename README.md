# Responsible and Explainable AI: labs

Hands-on labs for the book *Responsible and Explainable AI: Build It, Secure It, Audit It* by Sanjeev Jaiswal ([@jassics](https://github.com/jassics)).

All data is **synthetic**, invented for teaching. It says nothing about any real lender, employer or group of people. The code is written to teach one idea at a time and is not a production tool.

## Set up

You need Python **3.12 or 3.13**.

```bash
git clone https://github.com/jassics/responsible-explainable-ai-labs.git labs
cd labs
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python lab4_grounding.py         # quickest check that things work
```

Each lab has a saved output file (`labN_output.txt`) to compare with. Outputs were produced on Linux.

## The labs

| Lab | File | Book chapter | What you learn |
| --- | --- | --- | --- |
| 1 | `lab1_fairness.py` | 4 | Measure whether a model treats two groups differently |
| 2 | `lab2_explain.py` | 11 | SHAP and LIME, and whether they hold still |
| 3 | `lab3_privacy.py` | 5 | How "anonymous" data identifies people |
| 4 | `lab4_grounding.py` | 7 | Check an answer against its source |
| 5 | `lab5_routing.py` | 8 | Which cases a human should see |
| 6 | `lab6_drift.py` | 9 | Spot a model going stale |
| 7 | `lab7_fooling.py` | 15 | A model that lies to the explainer |
| 8 | `lab8_leakage.py` | 14 | How much of a model a caller can copy |
| 9 | `lab9_interpretable.py` | 10 | Readable model against black box |
| 10 | `lab10_decisionlog.py` | 16 | A log that shows if someone edited it |
| 11 | `lab11_thresholds.py` | 21 | Whether a pass is really a pass |
| 12 | `lab12_evidence.py` | 22 | An evidence pack an auditor can check |

`data.py` makes the shared loan data, `controls.csv` is the control list from Chapter 20, and `ex13_reason_check.py` is the Chapter 13 exercise.

## About the author

Created by [Sanjeev Jaiswal](https://sanjeevjaiswal.com), an independent [AI security architect](https://sanjeevjaiswal.com/ai-security-architect/) and advisor for startups. Connect on [LinkedIn](https://www.linkedin.com/in/jassics/).

## Licence

MIT. See `LICENSE`. Use and adapt the code freely; keep the copyright notice.
