#!/usr/bin/env python3
"""Assemble the arXiv upload for the paper and test that it compiles on its own.

    python3 -I tools/make_arxiv_bundle.py [output directory]     (default: ../vase-test-arxiv next to the repository)

Collects paper.tex, appendix.tex, the bibliography as compiled (paper.bbl), the style file and every figure file the
source pulls in; adds \\pdfoutput=1 as arXiv asks; compiles the copy in an empty directory; then writes
vase-test-arxiv.tar.gz and a text file with the fields for arXiv's submission form. Standard library only; needs pdflatex.
"""
import glob, os, re, shutil, subprocess, sys, tarfile, tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(REPO, "paper")
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(os.path.dirname(REPO), "vase-test-arxiv")


def included(tex_path, seen):
    """Every file reached from tex_path through \\input and \\includegraphics, as paths relative to paper/."""
    rel = os.path.relpath(tex_path, PAPER)
    if rel in seen:
        return
    seen.add(rel)
    src = re.sub(r"(?m)(?<!\\)%.*$", "", open(tex_path, encoding="utf-8").read())
    for name in re.findall(r"\\input\{([^}]+)\}", src):
        included(os.path.join(PAPER, name if name.endswith(".tex") else name + ".tex"), seen)
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", src):
        seen.add(name)


def plain(tex):
    t = re.sub(r"(?m)(?<!\\)%.*$", "", tex)
    t = t.replace("~", " ").replace("\\%", "%").replace("``", '"').replace("''", '"').replace("\\,", " ")
    t = re.sub(r"\\(?:emph|textbf|textit)\{([^}]*)\}", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def main():
    files = set()
    included(os.path.join(PAPER, "paper.tex"), files)
    files |= {"paper.bbl", "neurips_2026.sty"}
    missing = [f for f in files if not os.path.exists(os.path.join(PAPER, f))]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    work = tempfile.mkdtemp(prefix="arxiv_")
    for f in sorted(files):
        os.makedirs(os.path.dirname(os.path.join(work, f)) or work, exist_ok=True)
        shutil.copy2(os.path.join(PAPER, f), os.path.join(work, f))
    main_tex = os.path.join(work, "paper.tex")
    src = open(main_tex, encoding="utf-8").read()
    open(main_tex, "w", encoding="utf-8").write("\\pdfoutput=1\n" + src)
    # compile the copy in its own directory, as arXiv will (the .bbl is used as it is; bibtex is not run)
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(glob.glob(os.path.expanduser("~/.TinyTeX/bin/*")) + [os.path.expanduser("~/.local/bin"), env.get("PATH", "")])
    log = ""
    for _ in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        log = r.stdout
        if r.returncode != 0:
            print("\n".join(l for l in log.split("\n") if l.startswith("!") or "rror" in l)[:1500])
            raise SystemExit("the bundle does not compile on its own")
    full = open(os.path.join(work, "paper.log"), errors="replace").read()
    pages = re.search(r"Output written on paper\.pdf \((\d+) pages", full)
    undefined = sorted(set(re.findall(r"(?:Citation|Reference) `([^']+)' on page", full)))
    if undefined:
        raise SystemExit("undefined in the bundle: " + ", ".join(undefined))
    for junk in glob.glob(os.path.join(work, "paper.*")):
        if os.path.splitext(junk)[1] in (".aux", ".log", ".out", ".pdf", ".toc", ".blg"):
            os.remove(junk)
    os.makedirs(OUT, exist_ok=True)
    tar_path = os.path.join(OUT, "vase-test-arxiv.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        for root, _, names in os.walk(work):
            for n in sorted(names):
                p = os.path.join(root, n)
                tar.add(p, arcname=os.path.relpath(p, work))
    paper_src = open(os.path.join(PAPER, "paper.tex"), encoding="utf-8").read()
    title = plain(re.search(r"\\title\{(.*?)\}\s*\n\s*\\author", paper_src, re.S).group(1).replace("\\\\", " "))
    abstract = plain(re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", paper_src, re.S).group(1))
    both = paper_src + open(os.path.join(PAPER, "appendix.tex"), encoding="utf-8").read()
    nfig, ntab = len(re.findall(r"\\begin\{figure\}", both)), len(re.findall(r"\\begin\{table\}", both))
    meta = os.path.join(OUT, "arxiv_form_fields.txt")
    with open(meta, "w", encoding="utf-8") as fh:
        fh.write("Fields for arXiv's submission form\n\n")
        fh.write("Title:\n%s\n\n" % title)
        fh.write("Authors:\nFred Defokue, Clément Hongler\n\n")
        fh.write("Abstract (%d characters; arXiv's limit is 1920):\n%s\n\n" % (len(abstract), abstract))
        fh.write("Comments:\n%s pages, %d figures, %d tables. Code and data: https://github.com/freddefokue/vase-test\n\n" % (pages.group(1) if pages else "?", nfig, ntab))
        fh.write("Primary category: cs.AI   Cross-lists: cs.RO, cs.LG\n\n")
        fh.write("Licence: CC BY 4.0 (the licence the repository gives the paper)\n\n")
        fh.write("Upload: vase-test-arxiv.tar.gz (the main file is paper.tex; it is compiled with pdfLaTeX)\n")
    shutil.rmtree(work, ignore_errors=True)
    print("bundle: %s (%d KB, %d files); compiles on its own to %s pages" % (tar_path, os.path.getsize(tar_path) // 1024, len(files), pages.group(1) if pages else "?"))
    print("form fields: %s (abstract %d characters)" % (meta, len(abstract)))


if __name__ == "__main__":
    main()
