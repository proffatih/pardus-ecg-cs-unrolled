"""flatten_tex.py -- expand every \\input{...} of a LaTeX file recursively into
one self-contained .tex (macros of numbers.tex, the body, tables and the
bibliography included).  Comment-only lines of the inputs are dropped.

    python3 flatten_tex.py <in.tex> <out.tex>
"""
import os
import re
import sys

PAT = re.compile(r"\\input\{([^}]+)\}")


def expand(path, depth=0):
    if depth > 20:
        raise RuntimeError("input nesting too deep")
    base = os.path.dirname(os.path.abspath(path))
    out = []
    for line in open(path, encoding="utf-8"):
        if depth and re.match(r"^\s*%", line):
            continue

        def rep(m):
            name = m.group(1)
            p = os.path.join(base, name if name.endswith(".tex") else name + ".tex")
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
            return expand(p, depth + 1).rstrip("\n")
        out.append(PAT.sub(rep, line))
    return "".join(out)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    txt = expand(src)
    assert "\\input{" not in txt
    open(dst, "w", encoding="utf-8").write(txt)
    print(f"flattened {src} -> {dst} ({len(txt.splitlines())} lines)")
