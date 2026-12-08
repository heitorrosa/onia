#!/usr/bin/env python3
"""Render questions.jsonl into exam.md (stdlib only).

The interactive viewer lives in site/ and reads questions.jsonl at runtime,
so this script no longer emits exam.html.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
JSONL = HERE / "questions.jsonl"
OUT_MD = HERE / "exam.md"

GENERATED = "GENERATED - do not edit. Run `python build.py` to regenerate."


def load():
    records = []
    with JSONL.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                sys.exit("invalid JSON on line %d: %s" % (lineno, exc))
    return records


def orig_num(rec):
    m = re.search(r"#Q(\d+)", rec.get("source", ""))
    return m.group(1) if m else "?"


def md_block(rec):
    out = ["## %s \u00b7 Quest\u00e3o %s \u00b7 Eixo %d \u00b7 %s \u00b7 %s pts"
           % (rec["id"], orig_num(rec), rec["eixo"], rec["type"],
              rec["points"] if rec["points"] is not None else "?")]
    out += ["", rec["prompt_md"], ""]
    if rec["choices"]:
        out.append("**Alternativas**")
        out.append("")
        for c in rec["choices"]:
            out.append("- **%s)** %s" % (c["label"], c["text"]))
        out.append("")
    if rec["answer"]:
        out += ["**Resposta:** %s" % rec["answer"], ""]
    if rec["solution_md"]:
        out += ["### Resolu\u00e7\u00e3o", "", rec["solution_md"], ""]
    out += ["---", ""]
    return out


def main():
    records = load()
    if not records:
        sys.exit("no records in %s" % JSONL)
    counts = Counter(r["type"] for r in records)
    summary = "%d items: %s" % (len(records), ", ".join("%s=%d" % (t, counts[t]) for t in sorted(counts)))

    md = ["<!-- %s -->" % GENERATED, "", "# ONIA Written Problems", "", summary, "", "---", ""]
    for rec in records:
        md.extend(md_block(rec))
    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    print("items: %d" % len(records))
    print("wrote %s" % OUT_MD.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
