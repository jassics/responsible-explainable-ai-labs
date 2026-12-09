"""Lab 4: a deliberately simple groundedness gate, and what slips past it."""
import re

SOURCE = ("Refunds for prepaid orders are credited within 7 working days. "
          "Items in the innerwear category cannot be returned. "
          "A return request must be raised within 10 days of delivery.")

ANSWERS = [
    ("faithful",        "A return request must be raised within 10 days of delivery."),
    ("paraphrase",      "You have ten days after the parcel arrives to ask for a return."),
    ("wrong number",    "A return request must be raised within 30 days of delivery."),
    ("invented policy", "Premium members also get free doorstep exchange on all orders."),
    ("negation",        "Items in the innerwear category can be returned."),
    ("swapped number",  "Refunds for prepaid orders are credited within 10 working days."),
]

STOP = set("a an the for of in on to is are be within and must you your after all also get".split())

def words(t):
    return {w for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP}

def check(answer, source, threshold=0.7):
    sentences = re.split(r"(?<=\.)\s+", source)
    best = max(sentences, key=lambda s: len(words(answer) & words(s)))
    overlap = len(words(answer) & words(best)) / max(len(words(answer)), 1)
    bad_numbers = set(re.findall(r"\d+", answer)) - set(re.findall(r"\d+", best))
    return overlap, bad_numbers, overlap >= threshold and not bad_numbers

print(f"{'case':16s} {'truth':6s} {'overlap':>7s}  gate")
truth = {"faithful": True, "paraphrase": True}
for name, ans in ANSWERS:
    overlap, bad, ok = check(ans, SOURCE)
    ok_truth = truth.get(name, False)
    note = "" if ok == ok_truth else "   <-- gate is wrong"
    print(f"{name:16s} {str(ok_truth):6s} {overlap:7.2f}  {'PASS' if ok else 'BLOCK'}{note}")
