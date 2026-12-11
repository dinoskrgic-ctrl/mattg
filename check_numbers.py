"""Checks that every number in the paper is reproduced by the package.

Reads paper/mattg_dial_prb_v9.tex, pulls out every decimal number and every
integer of two or more digits from the text (citations, labels, references and
comments removed), and looks for each one, at the precision it is printed, in
outputs/*.txt, outputs/*.json and direct_solve/nl3.json. Numbers that are
inputs (data ranges, literature values, the setup of a calculation) are listed
in check_numbers_inputs.txt with the reason; anything else that is not found is
reported as unexplained.
"""
import glob
import os
import re
import sys

here = os.path.dirname(os.path.abspath(__file__))
tex = open(os.path.join(here, "paper", "mattg_dial_prb_v9.tex")).read()
tex = tex.split("\\begin{document}", 1)[1]
tex = re.sub(r"\\bibliography\{[^}]*\}", " ", tex)
tex = re.sub(r"\\(author|email|affiliation)\{[^}]*\}", " ", tex)
tex = re.sub(r"(?<!\\)%.*", "", tex)
tex = re.sub(r"\\(cite|ref|eqref|label|includegraphics|SI|hspace|vspace)(\[[^\]]*\])?\{[^}]*\}", " ", tex)
tex = re.sub(r"\\begin\{tabular\}\{[^}]*\}", " ", tex)

num_re = re.compile(r"(?<![\d.])(\d+\.\d+|\d{2,})(?![\d])")
found = {}
for m in num_re.finditer(tex):
    s = m.group(1)
    ctx = tex[max(0, m.start() - 40): m.end() + 25].replace("\n", " ")
    found.setdefault(s, []).append(ctx)

out_text = ""
for f in glob.glob(os.path.join(here, "outputs", "*.txt")) + glob.glob(os.path.join(here, "outputs", "*.json")) + [os.path.join(here, "direct_solve", "nl3.json"), os.path.join(here, "direct_solve", "RESULTS.md")]:
    if os.path.exists(f):
        out_text += open(f).read() + "\n"
out_nums = [float(v) for v in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?", out_text)]


src = []
for f in sorted(glob.glob(os.path.join(here, "outputs", "*.txt")) + glob.glob(os.path.join(here, "outputs", "*.json")) + [os.path.join(here, "direct_solve", "nl3.json"), os.path.join(here, "direct_solve", "RESULTS.md")]):
    if os.path.exists(f):
        for ln in open(f):
            for v in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?", ln):
                src.append((float(v), os.path.basename(f), ln.strip()[:90]))


def where(s):
    v = float(s)
    dec = len(s.split(".")[1]) if "." in s else 0
    tol = 0.5 * 10 ** (-dec) + 1e-12
    for o, f, ln in src:
        for scale in (1, 100, 1000):
            if abs(abs(o) * scale - v) <= tol:
                return f + ": " + ln
    return None


def reproduced(s):
    v = float(s)
    dec = len(s.split(".")[1]) if "." in s else 0
    tol = 0.5 * 10 ** (-dec) + 1e-12
    for o in out_nums:
        for scale in (1, 100, 1000):  # percent, kOhm -> Ohm
            if abs(abs(o) * scale - v) <= tol:
                return True
    return False


inputs = {}
inp_file = os.path.join(here, "check_numbers_inputs.txt")
if os.path.exists(inp_file):
    for line in open(inp_file):
        line = line.strip()
        if line and not line.startswith("#"):
            k, _, why = line.partition(" ")
            inputs[k] = why.strip()

n_rep = n_inp = 0
unexplained = []
for s, ctxs in found.items():
    ctx = ctxs[0]
    w = where(s)
    if w:
        n_rep += 1
        if "-v" in sys.argv:
            print("  %-10s <- %s" % (s, w))
    elif s in inputs:
        n_inp += 1
    else:
        unexplained.append((s, ctx))

print("numbers in the paper: %d" % len(found))
print("reproduced by outputs: %d" % n_rep)
print("inputs or setup (check_numbers_inputs.txt): %d" % n_inp)
print("unexplained: %d" % len(unexplained))
for s, ctx in unexplained:
    print("  %-10s ...%s..." % (s, ctx))
sys.exit(1 if unexplained else 0)
