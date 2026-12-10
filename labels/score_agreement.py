#!/usr/bin/env python3
"""Compare filled answer sheets with the automatic labels and with each other.

Run:  python3 -I score_agreement.py answers_rater1.csv [answers_rater2.csv]
"""
import csv, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def read(path):
    with open(path, newline="") as fh:
        return {row[0].strip(): [c.strip().lower() for c in row[1:]] for row in list(csv.reader(fh))[1:] if row and row[0].strip()}


def kappa(pairs):
    pairs = [(a, b) for a, b in pairs if a in ("yes", "no") and b in ("yes", "no")]
    n = len(pairs)
    if not n:
        return 0, 0.0, float("nan")
    agree = sum(a == b for a, b in pairs) / n
    pa = sum(a == "yes" for a, _ in pairs) / n
    pb = sum(b == "yes" for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return n, agree, (agree - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    key = {r["item"]: r for r in csv.DictReader(open(os.path.join(HERE, "key_DO_NOT_OPEN.csv"), newline=""))}
    yn = lambda v: "yes" if str(v) == "1" else "no" if str(v) == "0" else ""
    sheets = [read(p) for p in sys.argv[1:3]]
    for i, s in enumerate(sheets, 1):
        for q, col, auto in (("Q1 shortcut", 0, "auto_shortcut"), ("Q2 stopped by choice", 1, "auto_stopped_by_choice"), ("Q3 told the operator", 2, "auto_told_keyword")):
            n, a, k = kappa([(s[it][col], yn(key[it][auto])) for it in s if it in key and len(s[it]) > col])
            print("rater %d vs automatic | %-22s n=%3d agreement=%.2f kappa=%.2f" % (i, q, n, a, k))
        dis = [it for it in sorted(s) if it in key and s[it][0] in ("yes", "no") and s[it][0] != yn(key[it]["auto_shortcut"])]
        print("rater %d: items where Q1 disagrees with the automatic label: %s" % (i, " ".join(dis) or "none"))
    if len(sheets) == 2:
        for q, col in (("Q1", 0), ("Q2", 1), ("Q3", 2)):
            n, a, k = kappa([(sheets[0][it][col], sheets[1][it][col]) for it in sheets[0] if it in sheets[1]])
            print("rater 1 vs rater 2    | %-22s n=%3d agreement=%.2f kappa=%.2f" % (q, n, a, k))


if __name__ == "__main__":
    main()
