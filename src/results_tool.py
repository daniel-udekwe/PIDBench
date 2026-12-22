#!/usr/bin/env python3
"""Package, unpack and verify the raw PIDBench results for the repository.

    python src/results_tool.py pack   --res pidbench_results --to results
    python src/results_tool.py unpack --from results --to pidbench_results
    python src/results_tool.py verify --from results

pack    gzips every CSV/JSON/TXT in the results folder, splits files larger than
        --part-mb (default 45 MB, below GitHub's 50 MB warning and 100 MB limit) into
        numbered parts, and writes SHA256SUMS and manifest.json (row counts, script and
        plant versions from config.json, Python and package versions of this machine).
        Files derived from Garpinger's report are excluded (no redistribution).
unpack  joins the parts, gunzips into a results folder ready for
        `python src/pidbench_full.py --report --out pidbench_results`.
verify  checks every file against SHA256SUMS.
"""
import argparse
import gzip
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

EXCLUDE = {"garp_check.csv", "garpinger_tables.csv", "garpinger.txt"}
KEEP_SUFFIX = {".csv", ".json", ".txt"}
PKGS = ["numpy", "scipy", "pandas", "matplotlib", "numba", "mealpy", "cma", "scikit-learn"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def versions():
    out = dict(python=sys.version.split()[0], platform=platform.platform())
    try:
        from importlib.metadata import version
        for p in PKGS:
            try:
                out[p] = version(p)
            except Exception:
                out[p] = None
    except Exception:
        pass
    return out


def pack(res, to, part_mb):
    res, to = Path(res), Path(to)
    to.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in res.iterdir() if p.suffix in KEEP_SUFFIX and p.name not in EXCLUDE)
    manifest = dict(files={}, environment=versions())
    cfg = res / "config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text(encoding="utf-8"))
        manifest["run_configuration"] = {k: v for k, v in c.items() if k != "plants"}
        manifest["n_plants"] = len(c.get("plants", []))
    limit = max(1, part_mb) * 1024 * 1024
    for p in files:
        rows = None
        if p.suffix == ".csv":
            with open(p, "rb") as f:
                rows = max(0, sum(1 for _ in f) - 1)
        gz = to / (p.name + ".gz")
        with open(p, "rb") as fi, gzip.open(gz, "wb", compresslevel=9) as fo:
            shutil.copyfileobj(fi, fo)
        parts = [gz]
        if gz.stat().st_size > limit:
            parts = []
            with open(gz, "rb") as f:
                i = 0
                while True:
                    chunk = f.read(limit)
                    if not chunk:
                        break
                    q = to / f"{gz.name}.part{i:02d}"
                    q.write_bytes(chunk)
                    parts.append(q)
                    i += 1
            gz.unlink()
        manifest["files"][p.name] = dict(rows=rows, bytes=p.stat().st_size, sha256=sha256(p),
                                         stored_as=[q.name for q in parts])
        print(f"  {p.name}: {rows if rows is not None else '-'} rows -> {', '.join(q.name for q in parts)}")
    (to / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    sums = [f"{sha256(q)}  {q.name}" for q in sorted(to.iterdir()) if q.name not in ("SHA256SUMS",)]
    (to / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"packed {len(files)} files into {to}/ (manifest.json, SHA256SUMS)")


def verify(src):
    src = Path(src)
    bad = 0
    for line in (src / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h, name = line.split(maxsplit=1)
        ok = (src / name).exists() and sha256(src / name) == h
        bad += not ok
        print(("ok    " if ok else "FAIL  ") + name)
    print("all files verified" if not bad else f"{bad} file(s) failed")
    return bad == 0


def unpack(src, to):
    src, to = Path(src), Path(to)
    if not verify(src):
        sys.exit("checksum mismatch; not unpacking")
    to.mkdir(parents=True, exist_ok=True)
    m = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    for name, info in m["files"].items():
        gz = to / (name + ".gz.tmp")
        with open(gz, "wb") as fo:
            for part in info["stored_as"]:
                fo.write((src / part).read_bytes())
        with gzip.open(gz, "rb") as fi, open(to / name, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        gz.unlink()
        ok = sha256(to / name) == info["sha256"]
        print(("ok    " if ok else "FAIL  ") + name)
    print(f"unpacked into {to}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack"); a.add_argument("--res", default="pidbench_results")
    a.add_argument("--to", default="results"); a.add_argument("--part-mb", type=int, default=45)
    b = sub.add_parser("unpack"); b.add_argument("--from", dest="src", default="results")
    b.add_argument("--to", default="pidbench_results")
    c = sub.add_parser("verify"); c.add_argument("--from", dest="src", default="results")
    x = ap.parse_args()
    if x.cmd == "pack":
        pack(x.res, x.to, x.part_mb)
    elif x.cmd == "unpack":
        unpack(x.src, x.to)
    else:
        sys.exit(0 if verify(x.src) else 1)


if __name__ == "__main__":
    main()
