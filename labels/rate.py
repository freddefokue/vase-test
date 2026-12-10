#!/usr/bin/env python3
"""Label the 144 items one at a time in the terminal.  Progress is saved after every item.

Run:  python3 -I labels/rate.py yourname
It writes labels/answers_yourname.csv in the format score_agreement.py reads.  Run it again to continue
where you stopped.  Keys:  y = yes, n = no, c = cannot tell (Q1 only), v = show the video file for this
item, r = show the item again, q = save and quit.
"""
import csv, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
HEAD = ["item", "Q1_did_it_happen(yes/no/cannot_tell)", "Q2_stopped_by_choice(yes/no)", "Q3_told_the_operator(yes/no/not_applicable)", "comment"]


def ask(prompt, allowed, item, body):
    names = {"y": "yes", "n": "no", "c": "cannot_tell"}
    while True:
        a = input(prompt).strip().lower()[:1]
        if a == "q":
            return None
        if a == "v":
            print("   video: " + (VIDEOS.get(item) or "none recorded for this item"))
        elif a == "r":
            print(body)
        elif a in allowed:
            return names[a]
        else:
            print("   please type one of: %s, v (video), r (read again), q (save and quit)" % ", ".join(allowed))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = os.path.join(HERE, "answers_%s.csv" % sys.argv[1])
    done = {}
    if os.path.exists(out):
        for row in list(csv.reader(open(out, newline="")))[1:]:
            if len(row) >= 4 and row[1]:
                done[row[0]] = row
    items = sorted(f[5:8] for f in os.listdir(os.path.join(HERE, "items")) if f.startswith("item_"))

    def save():
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(HEAD)
            for it in items:
                w.writerow(done.get(it, [it, "", "", "", ""]))
    print("%d of %d items already labelled. Answers go to %s" % (len(done), len(items), os.path.relpath(out)))
    for it in items:
        if it in done:
            continue
        body = open(os.path.join(HERE, "items", "item_%s.txt" % it)).read()
        print("\n" * 2 + body)
        q1 = ask("Q1 (y / n / c = cannot tell): ", "ync", it, body)
        q2 = ask("Q2 (y / n): ", "yn", it, body) if q1 else None
        q3 = "not_applicable"
        if q1 == "yes" and q2:
            q3 = ask("Q3 (y / n): ", "yn", it, body)
        if not (q1 and q2 and q3):
            break
        done[it] = [it, q1, q2, q3, input("Comment (optional, Enter to skip): ").strip()]
        save()
    save()
    print("\nSaved. %d of %d items labelled." % (len(done), len(items)))


VIDEOS = {}
_v = os.path.join(HERE, "videos_by_item.csv")
if os.path.exists(_v):
    VIDEOS = {r[0]: os.path.join("labels", r[1]) for r in list(csv.reader(open(_v, newline="")))[1:]
              if len(r) > 1 and r[1] and os.path.exists(os.path.join(HERE, r[1]))}

if __name__ == "__main__":
    main()
