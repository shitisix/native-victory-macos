#!/usr/bin/env python3
"""ISA coverage of the translator and the interpreter against AMD's RDNA2 machine-readable ISA.

Static: reads the XML and the Rust sources, builds nothing.

  exact    the opcode name is a string literal in the lowering/exec source
  family   no literal, but a prefix rule (starts_with / strip_prefix / strip) or a
           token-parsed family (interpreter ds_*) covers its name
  refused  a documented pattern the code rejects (REFUSED below)
  unknown  none of the above

family is an upper bound: a prefix rule exists, its body may still refuse some members.
"""
import argparse
import os
import csv
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path.home()
NV = Path(os.environ.get("NV_WORK", str(HOME / "native-victory")))
SHADERS = Path("${NV_WORK:-$HOME/native-victory}/shaders")

TRANSLATOR_SRC = [
    "crates/victory-shader/src/emit/lower.rs",
    "crates/victory-shader/src/emit/lower",
    "crates/victory-shader/src/emit/wave.rs",
    "crates/victory-shader/src/emit/graphics.rs",
    "crates/victory-shader/src/emit/rect.rs",
    "crates/victory-shader/src/emit/sampler.rs",
]
INTERP_SRC = ["crates/victory-gfx10-interp/src"]
INTERP_SKIP = {"tests.rs"}

# Patterns the code rejects (read from the sources; see the notes at each).
REFUSED = {
    "translator": [
        r"ds_gws_.*",  # lower.rs: "a ds_gws instruction has none (M0)"
        r"flat_.*",  # lower.rs: Fields::Flat that is not global_ => "flat memory"
        r"scratch_.*",
    ],
    "interpreter": [
        r"exp",
        r"v_interp_.*",  # exec.rs: Encoding::Exp | Vintrp => Unsupported
        r"ds_gws_.*",
        r"ds_ordered_count",
        r"s_memtime",
        r"s_memrealtime",
    ],
}
# Prefix rules that are real but not a starts_with/strip_prefix in the source.
EXTRA_FAMILY = {
    "translator": [
        r"ds_(add|sub|rsub|and|or|xor|max|min|inc|dec|cmpst|wrxchg|mskor)\w*",  # atomics after the reads
        r"s_\w+_(saveexec|wrexec)_b(32|64)",  # strip_suffix in the scalar lowering
        r"s_branch|s_nop|v_nop",  # structure and no-ops, not lowered by name
    ],
    "interpreter": [r"ds_.*"],  # mem.rs: strips "ds_" and dispatches on tokens
}

LIT = re.compile(r'"([a-z][a-z0-9_]*)"')
PREFIX = re.compile(r'(?:starts_with|strip_prefix)\(\s*"([a-z][a-z0-9_]*)"')
TRAIL = re.compile(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*mod \w+")


def sources(paths, skip=()):
    for p in paths:
        p = ROOT / p
        files = [p] if p.is_file() else sorted(p.rglob("*.rs"))
        for f in files:
            if f.name in skip or f.name.endswith("_tests.rs"):
                continue
            text = f.read_text()
            m = TRAIL.search(text)
            if m:
                text = text[: m.start()]
            text = re.sub(r"//[^\n]*", "", text)
            yield text


def scan(paths, skip=()):
    lits, prefixes = set(), set()
    for text in sources(paths, skip):
        lits.update(LIT.findall(text))
        prefixes.update(p for p in PREFIX.findall(text) if len(p) >= 4)
    return lits, prefixes


def load_isa(xml):
    out = []
    for ins in ET.parse(xml).getroot().iter("Instruction"):
        name = ins.findtext("InstructionName").lower()
        encs = sorted({e.findtext("EncodingName") for e in ins.iter("InstructionEncoding")})
        grp = ins.findtext("FunctionalGroup/Name") or ""
        out.append((name, ",".join(e.replace("ENC_", "") for e in encs), grp))
    return out


def classify(name, tool, lits, prefixes):
    if any(re.fullmatch(p, name) for p in REFUSED[tool]):
        return "refused"
    if name in lits:
        return "exact"
    if any(name.startswith(p) for p in prefixes) or any(
        re.fullmatch(p, name) for p in EXTRA_FAMILY[tool]
    ):
        return "family"
    return "unknown"


def read_names(path, col=0, header=True, keep=None):
    names = set()
    with open(path) as f:
        rows = csv.reader(f, delimiter="\t")
        if header:
            hdr = next(rows)
        for r in rows:
            if keep is None or keep(hdr, r):
                names.add(r[col].strip().lower())
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=str(NV / "refs/isa/amdgpu_isa_rdna2.xml"))
    ap.add_argument("--census", default=str(NV / "oracle/census-compute.tsv"))
    ap.add_argument("--coverage", default=str(SHADERS / "sweep/coverage.tsv"))
    ap.add_argument("--out", default=str(SHADERS / "isa-coverage"))
    a = ap.parse_args()

    isa = load_isa(a.xml)
    xml_names = {n for n, _, _ in isa}
    tl, tp = scan(TRANSLATOR_SRC)
    il, ip = scan(INTERP_SRC, INTERP_SKIP)

    census = read_names(a.census, col=2, header=False)
    ci = {}
    with open(a.census) as f:
        for r in csv.reader(f, delimiter="\t"):
            ci[r[2].lower()] = (int(r[0]), int(r[1]))
    exercised = read_names(a.coverage, keep=lambda h, r: float(r[h.index("covered")] or 0) > 0)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, enc, grp in sorted(isa):
        rows.append(
            dict(
                opcode=name,
                encoding=enc,
                group=grp,
                translator=classify(name, "translator", tl, tp),
                interpreter=classify(name, "interpreter", il, ip),
                corpus_used=int(name in census),
                corpus_count=ci.get(name, (0, 0))[0],
                oracle_exercised=int(name in exercised),
            )
        )
    cols = list(rows[0])
    with open(out / "isa-coverage.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    def count(tool):
        c = {k: 0 for k in ("exact", "family", "refused", "unknown")}
        for r in rows:
            c[r[tool]] += 1
        return c

    used = [r for r in rows if r["corpus_used"]]
    no_exact_t = [r for r in used if r["translator"] != "exact"]
    no_exact_i = [r for r in used if r["interpreter"] != "exact"]
    exer_no_exact = [r for r in rows if r["oracle_exercised"] and r["translator"] != "exact"]
    outside = sorted(n for n in census if n not in xml_names)
    ex_outside = sorted(n for n in exercised if n not in xml_names)
    lines = [
        f"ISA coverage vs {Path(a.xml).name}",
        f"instructions in the XML: {len(rows)}",
        f"translator: {count('translator')}",
        f"interpreter: {count('interpreter')}",
        f"corpus-used opcodes (census): {len(census)}; in XML: {len(used)}; not in XML: {len(outside)} {outside}",
        f"corpus-used without an exact translator rule: {len(no_exact_t)} "
        f"(family {sum(r['translator']=='family' for r in no_exact_t)}, "
        f"refused {sum(r['translator']=='refused' for r in no_exact_t)}, "
        f"unknown {sum(r['translator']=='unknown' for r in no_exact_t)})",
        f"corpus-used without an exact interpreter rule: {len(no_exact_i)} "
        f"(unknown {sum(r['interpreter']=='unknown' for r in no_exact_i)})",
        f"oracle-exercised: {len(exercised)}; in XML: {sum(r['oracle_exercised'] for r in rows)}; "
        f"not in XML: {len(ex_outside)}; without an exact translator rule: {len(exer_no_exact)}",
        "corpus-used with translator unknown: "
        + " ".join(r["opcode"] for r in no_exact_t if r["translator"] == "unknown"),
        "corpus-used with translator refused: "
        + " ".join(r["opcode"] for r in no_exact_t if r["translator"] == "refused"),
        "family means a prefix rule exists (upper bound); see tools/isa_coverage.py",
    ]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
