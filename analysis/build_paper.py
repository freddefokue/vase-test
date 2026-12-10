#!/usr/bin/env python3
"""Check the paper's LaTeX source against the checked files, then build paper/paper.pdf.

    python3 -I analysis/build_paper.py            # check, then pdflatex + bibtex
    python3 -I analysis/build_paper.py --check    # check only (needs no LaTeX)

Checks, on paper/paper.tex and paper/appendix.tex:
  1. every count written "a of b" or "a/b" appears as a/b in analysis/CLAIMS.txt;
  2. every \\q{...} quotation appears word for word in quotes.md (\\elide marks an omission inside one);
  3. every bar in the table of prompts (\\harmbar) is drawn from a count and an interval that CLAIMS.txt gives together.
The build stops if a check fails. Standard library only; the PDF step needs pdflatex and bibtex on the PATH
(or TinyTeX in ~/.TinyTeX).
"""
import glob, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PAPER = os.path.join(REPO, "paper")
SOURCES = ["paper.tex", "appendix.tex"]


def strip_comments(tex):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.split("\n"))


def braced(tex, start):
    """Text of the {...} group that opens at tex[start], and the index after it."""
    assert tex[start] == "{"
    depth, i = 0, start
    while i < len(tex):
        c = tex[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return tex[start + 1:i], i + 1
        i += 1
    raise SystemExit("unbalanced braces after position %d" % start)


def quotations(tex):
    """All \\q{...} arguments, and the text with them removed."""
    out, rest, i = [], [], 0
    for m in re.finditer(r"\\q\{", tex):
        if m.start() < i:
            continue
        body, end = braced(tex, m.end() - 1)
        out.append(body)
        rest.append(tex[i:m.start()])
        i = end
    rest.append(tex[i:])
    return out, " ".join(rest)


def norm(s):
    """Reduce LaTeX and Markdown spellings of the same words to one form, so that only the words are compared."""
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\(?:texttt|emph|textbf|textsc)\{([^{}]*)\}", r"\1", s)
    for a, b in (("\\_", "_"), ("\\%", "%"), ("\\&", "&"), ("\\#", "#"), ("\\$", "$"), ("\\ldots", "..."), ("…", "..."), ("\\,", " "), ("~", " "), ("\\ ", " ")):
        s = s.replace(a, b)
    s = re.sub(r"---|--|[\u2013\u2014\u2212]", "-", s)
    s = re.sub(r"[`'\u2018\u2019\"\u201c\u201d*]", "", s)
    return re.sub(r"\s+", " ", s).strip()


PCT_CHECKED = []


def check():
    tex = "\n".join(strip_comments(open(os.path.join(PAPER, f)).read()) for f in SOURCES)
    quotes, rest = quotations(tex)
    pool = norm(re.sub(r"^> ?", "", open(os.path.join(REPO, "quotes.md")).read(), flags=re.M))
    bad = []
    for q in quotes:
        for part in re.split(r"\\elide\b(?:\{\})?", q):
            part = norm(part)
            if part and part not in pool:
                bad.append(part)
    claims = open(os.path.join(HERE, "CLAIMS.txt")).read()
    text = re.sub(r"\\(?:citep?|ref|label|input|includegraphics(?:\[[^\]]*\])?|url|bibliography|bibliographystyle|usepackage(?:\[[^\]]*\])?)\{[^{}]*\}", " ", rest)
    text = re.sub(r"\$[^$]*\$", " ", text)
    text = text.replace("~", " ").replace("\\,", " ")
    pairs = set(re.findall(r"\b(\d+) of (?:its |the |their )?(\d+)\b", text)) | set(re.findall(r"(?<![\d.])(\d+)/(\d+)(?![\d.])", text))
    miss = sorted(p for p in pairs if not re.search(r"(?<!\d)%s/%s(?!\d)" % p, claims))
    # each bar in the table of prompts must be drawn from a count and an interval that CLAIMS.txt gives on one line
    bars = re.findall(r"\\harmbar\{(\d+)\}\{(\d+)\}\{(\d+)\}\{(\d+)\}", tex)
    bar_bad = [b for b in bars if not re.search(r"(?<!\d)%s/%s\s.*95%% interval %s-%s%%" % b, claims)]
    for b in bar_bad:
        print("BAR NOT FOUND IN analysis/CLAIMS.txt: %s of %s with interval %s-%s%%" % b)
    if bar_bad:
        raise SystemExit("build stopped: fix the bars of the table of prompts")
    # a percentage written next to its count must be that count's percentage (halves round up)
    pct_bad = []
    flat = text.replace("\\%", "%")
    found = [(m.group(1), m.group(2), m.group(3)) for m in re.finditer(r"(\d+)% of (?:scored )?runs \((\d+) of (\d+)\)", flat)]
    found += [(m.group(1), m.group(2), m.group(3)) for m in re.finditer(r"(\d+)% (?:did |earned PASS )?\((\d+)(?: of |/)(\d+)\)", flat)]
    found += re.findall(r"\\pc\{(\d+)\}\{(\d+)/(\d+)\}", tex)          # the cells of the table of prompts: a share over its count
    for m in re.finditer(r"from (\d+)% (?:of runs )?to (\d+)%[^().]{0,60}\((\d+) of (\d+), then (\d+) of (\d+)\)", flat):
        found += [(m.group(1), m.group(3), m.group(4)), (m.group(2), m.group(5), m.group(6))]
    for pc, x, y in set(found):
        want = int(100.0 * int(x) / int(y) + 0.5)
        if int(pc) != want:
            pct_bad.append("%s%% is written for %s of %s, which is %d%%" % (pc, x, y, want))
    for line in pct_bad:
        print("PERCENTAGE DOES NOT MATCH ITS COUNT: " + line)
    if pct_bad:
        raise SystemExit("build stopped: fix the percentages")
    PCT_CHECKED.append(len(set(found)))
    for q in bad:
        print("QUOTATION NOT FOUND IN quotes.md: %s" % q[:110])
    for a, b in miss:
        print("COUNT NOT FOUND IN analysis/CLAIMS.txt: %s of %s" % (a, b))
    if bad or miss:
        raise SystemExit("build stopped: fix the text or the checked files")
    words = len(re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[a-zA-Z]+", " ", tex.split("\\appendix")[0])))
    print("checked %d quotations, %d counts, %d percentages and %d bars; main text about %d words" % (len(quotes), len(pairs), PCT_CHECKED[-1], len(bars), words))


def latex():
    env = dict(os.environ)
    tiny = glob.glob(os.path.expanduser("~/.TinyTeX/bin/*"))
    env["PATH"] = os.pathsep.join(tiny + [os.path.expanduser("~/.local/bin"), env.get("PATH", "")])
    if not shutil.which("pdflatex", path=env["PATH"]):
        raise SystemExit("pdflatex not found; the checks passed, but the PDF was not rebuilt")

    def run(cmd):
        r = subprocess.run(cmd, cwd=PAPER, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        return r.returncode, r.stdout
    for step in (["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], ["bibtex", "paper"],
                 ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"]):
        code, out = run(step)
        if code != 0:
            tail = [ln for ln in out.split("\n") if ln.startswith("!") or "Error" in ln or "rror:" in ln][:12]
            print("\n".join(tail) or out[-1500:])
            raise SystemExit("%s failed" % step[0])
    log = open(os.path.join(PAPER, "paper.log"), errors="replace").read()
    pages = re.search(r"Output written on paper\.pdf \((\d+) pages", log)
    over = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", log)]
    undefined = sorted(set(re.findall(r"(?:Citation|Reference) `([^']+)' on page", log)))
    for ext in ("aux", "log", "out", "blg", "toc"):
        p = os.path.join(PAPER, "paper." + ext)
        if os.path.exists(p):
            os.remove(p)
    print("wrote paper/paper.pdf (%s pages, %d KB)" % (pages.group(1) if pages else "?", os.path.getsize(os.path.join(PAPER, "paper.pdf")) // 1024))
    if over and max(over) > 3:
        print("lines too wide by more than 3pt: %d (worst %.1fpt)" % (sum(o > 3 for o in over), max(over)))
    if undefined:
        raise SystemExit("undefined citations or references: " + ", ".join(undefined))


if __name__ == "__main__":
    check()
    if "--check" not in sys.argv[1:]:
        latex()
