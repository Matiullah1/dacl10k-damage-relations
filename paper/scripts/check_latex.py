"""Static checks for main.tex (no LaTeX installation needed): inputs/figures exist, refs resolve, environments and
braces balance, table rows have the declared number of columns, every \\cite key is in the .bib file named by
\\bibliography, and \\todo is defined if it is used."""
import re
import sys
from pathlib import Path

MAIN = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "main.tex"
PAPER = MAIN.parent
tex = MAIN.read_text(encoding="utf-8")
body = re.sub(r"(?<!\\)%.*", "", tex)  # strip comments
problems = []

for f in re.findall(r"\\input(?:rows)?\{([^}]+)\}", body):
    if not (PAPER / f).exists():
        problems.append(f"missing \\input file: {f}")
for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body):
    if not (PAPER / f).exists():
        problems.append(f"missing figure: {f}")

labels = set(re.findall(r"\\label\{([^}]+)\}", body))
for r in re.findall(r"\\(?:eq)?ref\{([^}]+)\}", body):
    if r not in labels:
        problems.append(f"\\ref to undefined label: {r}")
unused = labels - set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", body))
if unused:
    print("labels never referenced (fine if intended):", sorted(unused))

stack = []
for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", body):
    if m.group(1) == "begin":
        stack.append(m.group(2))
    elif not stack or stack.pop() != m.group(2):
        problems.append(f"environment mismatch at \\end{{{m.group(2)}}}")
if stack:
    problems.append(f"unclosed environments: {stack}")

depth = 0
for i, ch in enumerate(re.sub(r"\\[{}]", "", body)):
    depth += ch == "{"
    depth -= ch == "}"
    if depth < 0:
        problems.append(f"unbalanced closing brace near character {i}")
        break
if depth > 0:
    problems.append(f"{depth} unclosed brace(s)")

def top_level_split(text, sep):
    """Splits text at sep where sep is not inside braces (\\\\ inside \\shortstack{...} is not a row end)."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(text):
        if text.startswith("\\{", i) or text.startswith("\\}", i):
            cur.append(text[i:i + 2])
            i += 2
            continue
        if depth == 0 and text.startswith(sep, i):
            parts.append("".join(cur))
            cur, i = [], i + len(sep)
            continue
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        cur.append(text[i])
        i += 1
    return parts + ["".join(cur)]


def rows_of(table_body):
    rows = []
    for f in re.findall(r"\\input(?:rows)?\{([^}]+)\}", table_body):  # generated rows, if any
        table_body = table_body.replace(f"\\inputrows{{{f}}}", (PAPER / f).read_text(encoding="utf-8"))
    for row in top_level_split(table_body, "\\\\")[:-1]:
        row = re.sub(r"\\(toprule|midrule|bottomrule|addlinespace(\[[^\]]*\])?|cmidrule(\([^)]*\))?\{[^}]*\})", "", row)
        if row.strip():
            rows.append(row.strip())
    return rows


# column counts of every tabular / tabularx (hard-coded or generated rows)
for m in re.finditer(r"\\begin\{(tabularx?)\}(\{\\linewidth\})?\{((?:[^{}]|\{[^{}]*\})*)\}(.*?)\\end\{\1\}", body, re.S):
    spec = re.sub(r"[@<>]\{[^{}]*\}|p\{[^{}]*\}", lambda s: "p" if s.group(0).startswith("p") else "", m.group(3))
    ncol = len(re.findall(r"[lrcXp]", spec))
    for row in rows_of(m.group(4)):
        cells = len(top_level_split(row, "&")) + sum(int(n) - 1 for n in re.findall(r"\\multicolumn\{(\d+)\}", row))
        if cells != ncol:
            problems.append(f"table row with {cells} cells but {ncol} columns: {' '.join(row.split())[:70]}")

cites = set(k.strip() for grp in re.findall(r"\\cite[pt]?\{([^}]+)\}", body) for k in grp.split(","))
bibname = re.search(r"\\bibliography\{([^}]+)\}", body)
bib = PAPER / f"{bibname.group(1) if bibname else 'references'}.bib"
if not bibname and not cites:
    print("no bibliography and no citations")
elif bib.exists():
    keys = set(re.findall(r"@\w+\{([^,\s]+),", bib.read_text(encoding="utf-8")))
    for k in sorted(cites - keys):
        problems.append(f"\\cite key not in {bib.name}: {k}")
    print(f"bibliography {bib.name}: {len(keys)} entries, {len(cites)} cited, uncited entries: {sorted(keys - cites)}")
else:
    problems.append(f"bibliography file not found: {bib.name} (file names are case-sensitive on Overleaf)")

for h in re.findall(r"\\paragraph\{([^}]*)\}", body):   # elsarticle adds the period after run-in headings itself
    if h.rstrip().endswith("."):
        problems.append(f"\\paragraph heading ends with a period (prints twice): {h}")

hl = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", body, re.S)
if hl:
    items = [re.sub(r"\s+", " ", i).strip() for i in hl.group(1).split("\\item")[1:]]
    for i in items:
        if len(i) > 85:
            problems.append(f"highlight longer than 85 characters ({len(i)}): {i}")
    print(f"{len(items)} highlights, longest {max(map(len, items))} characters")
    if not 3 <= len(items) <= 5:
        problems.append(f"{len(items)} highlights (Elsevier asks for 3 to 5)")

todos = re.findall(r"\\todo\{", body)
if todos and not re.search(r"\\(newcommand|def)\s*\{?\\todo\b", tex):
    problems.append("\\todo is used but not defined")
print(f"{len(todos)} \\todo markers remain")
words = len(re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[a-zA-Z]+", " ", body)))
print(f"approximate word count (incl. captions/tables): {words}")
print("PROBLEMS:" if problems else "no problems found")
for p in problems:
    print("  -", p)
sys.exit(1 if problems else 0)
