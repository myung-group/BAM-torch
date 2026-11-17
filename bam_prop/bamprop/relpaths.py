"""Rewrite the file paths of a models.yaml that point inside an installation folder as paths relative to the yaml.

    python3 relpaths.py --root /old/pipeline [--root ...] [--out-dir DIR --base BASE] models.yaml ...

Text-only (standard library, no yaml): comments and layout stay, and only the values of path-like keys
(path, pkl, train, valid, foundation_model and `- ` list items of uq.members) are touched; paths quoted inside
descriptions or bias notes are left alone. `--root` is the absolute folder the paths were written under (the original
installation when repairing a copy elsewhere); the relative path is computed as if the yaml still sat there.
Used by pack_release.sh (on the packed copies only) and to repair an unpacked release (2026-10-12).
"""
import argparse, os, re, sys

KEYS = r"(?:path|pkl|train|valid|foundation_model)"
LINE = re.compile(r"^(\s*(?:-\s+)?(?:" + KEYS + r":\s+)?)(['\"]?)(/[^'\"\s#]+)\2(\s*(?:#.*)?)$")


def rewrite(text, yaml_rel, roots):
    """yaml_rel = location of the yaml relative to its installation root (e.g. aluminum/models.yaml)."""
    n = 0
    out = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\n")
        m = LINE.match(body)
        if m and (re.search(KEYS + r":", m.group(1)) or m.group(1).strip() == "-"):
            p = os.path.normpath(m.group(3))
            for r in roots:
                r = os.path.normpath(r)
                if p.startswith(r + os.sep):
                    rel = os.path.relpath(os.path.join(r, p[len(r) + 1:]), os.path.join(r, os.path.dirname(yaml_rel)))
                    body = f"{m.group(1)}{rel}{m.group(4)}"
                    n += 1
                    break
        out.append(body + ("\n" if line.endswith("\n") else ""))
    return "".join(out), n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--root", action="append", required=True, help="absolute installation folder the paths point into (repeatable)")
    ap.add_argument("--base", help="installation folder the given files live in (default: the first --root)")
    ap.add_argument("--out-dir", help="write the rewritten files under this folder (same relative layout) instead of in place")
    a = ap.parse_args(argv)
    base = os.path.abspath(a.base or a.root[0])
    for f in a.files:
        yaml_rel = os.path.relpath(os.path.abspath(f), base)
        text, n = rewrite(open(f).read(), yaml_rel, a.root)
        dst = os.path.join(a.out_dir, yaml_rel) if a.out_dir else f
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        with open(dst, "w") as fh:
            fh.write(text)
        print(f"{f}: {n} path(s) made relative" + (f" -> {dst}" if a.out_dir else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
