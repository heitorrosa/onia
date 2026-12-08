#!/usr/bin/env python3
"""Validate a questions JSONL file (stdlib only). Exit 0 when every record is valid.

Usage: python validate.py [path]   (default: questions.jsonl next to this script)
"""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "questions.jsonl"

TYPES = {"mc", "code_reading", "practical", "dissertation"}
REQUIRED = ["id", "eixo", "phase", "type", "prompt_md", "assets", "choices", "answer",
            "rubric", "solution_md", "points", "difficulty", "source", "tags"]
ID_RE = re.compile(r"^onia-q\d{3}$")


def normalize(text):
    """Accent/case/punctuation-insensitive form used for duplicate detection."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def check(rec, lineno, seen, prompts):
    errors = []

    def err(msg):
        errors.append("line %d (%s): %s" % (lineno, rec.get("id", "?"), msg))

    missing = [k for k in REQUIRED if k not in rec]
    if missing:
        err("missing keys: %s" % ", ".join(missing))
        return errors
    extra = [k for k in rec if k not in REQUIRED]
    if extra:
        err("unknown keys: %s" % ", ".join(extra))

    rid = rec["id"]
    if not isinstance(rid, str) or not ID_RE.match(rid):
        err("id must match onia-qNNN")
    elif rid in seen:
        err("duplicate id (also line %d)" % seen[rid])
    else:
        seen[rid] = lineno

    if not isinstance(rec["eixo"], int) or not 1 <= rec["eixo"] <= 8:
        err("eixo must be an int in 1..8")
    if rec["phase"] is not None and not isinstance(rec["phase"], str):
        err("phase must be a string or null")
    if rec["type"] not in TYPES:
        err("type must be one of %s" % sorted(TYPES))

    prompt = rec["prompt_md"]
    if not isinstance(prompt, str) or not prompt.strip():
        err("prompt_md must be a non-empty string")
    else:
        key = normalize(prompt)
        if key in prompts:
            err("duplicate prompt (normalized) of %s" % prompts[key])
        else:
            prompts[key] = rid

    if not isinstance(rec["assets"], list) or any(not isinstance(a, str) for a in rec["assets"]):
        err("assets must be a list of strings")

    choices = rec["choices"]
    labels = []
    if not isinstance(choices, list):
        err("choices must be a list")
        choices = []
    for i, c in enumerate(choices):
        if not isinstance(c, dict) or set(c) != {"label", "text"}:
            err("choices[%d] must be {label, text}" % i)
            continue
        if not isinstance(c["label"], str) or not re.match(r"^[A-E]$", c["label"]):
            err("choices[%d].label must be A-E" % i)
        if not isinstance(c["text"], str) or not c["text"].strip():
            err("choices[%d].text must be non-empty" % i)
        labels.append(c["label"])
    if len(set(labels)) != len(labels):
        err("choice labels must be unique")
    if rec["type"] == "mc" and len(choices) < 2:
        err("mc record needs at least 2 choices")

    answer = rec["answer"]
    if answer is not None:
        if not isinstance(answer, str):
            err("answer must be a string or null")
        elif rec["type"] == "mc" and answer not in labels:
            err("answer %r is not one of the choice labels %s" % (answer, labels))

    for key in ("rubric", "solution_md"):
        if rec[key] is not None and not isinstance(rec[key], str):
            err("%s must be a string or null" % key)
    if rec["points"] is not None and (not isinstance(rec["points"], int) or rec["points"] <= 0):
        err("points must be a positive int or null")
    if rec["difficulty"] is not None and not isinstance(rec["difficulty"], str):
        err("difficulty must be a string or null")
    if not isinstance(rec["source"], str) or not rec["source"].strip():
        err("source must be a non-empty string")
    if not isinstance(rec["tags"], list) or any(not isinstance(t, str) for t in rec["tags"]):
        err("tags must be a list of strings")
    return errors


def main(argv):
    path = Path(argv[1]) if len(argv) > 1 else DEFAULT
    if not path.exists():
        print("FAIL: %s not found" % path)
        return 1
    records = []
    errors = []
    seen = {}
    prompts = {}
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append("line %d: invalid JSON: %s" % (lineno, exc))
                continue
            if not isinstance(rec, dict):
                errors.append("line %d: record must be an object" % lineno)
                continue
            errors.extend(check(rec, lineno, seen, prompts))
            records.append(rec)

    if errors:
        for e in errors:
            print("ERROR", e)
        print("FAIL: %d error(s) in %d record(s)" % (len(errors), len(records)))
        return 1

    by_type = Counter(r["type"] for r in records)
    by_eixo = Counter(r["eixo"] for r in records)
    by_phase = Counter(str(r["phase"]) for r in records)
    mc_no_answer = [r["id"] for r in records if r["type"] == "mc" and r["answer"] is None]
    no_solution = [r["id"] for r in records if r["solution_md"] is None]
    print("OK: %d records valid (%s)" % (len(records), path.name))
    print("per type: " + ", ".join("%s=%d" % (t, by_type.get(t, 0)) for t in sorted(TYPES)))
    print("per eixo: " + ", ".join("eixo%d=%d" % (e, by_eixo.get(e, 0)) for e in range(1, 9)))
    print("per phase: " + ", ".join("%s=%d" % (p, n) for p, n in sorted(by_phase.items())))
    if mc_no_answer:
        print("WARN: %d mc without answer (needs-human): %s" % (len(mc_no_answer), ", ".join(mc_no_answer)))
    if no_solution:
        print("WARN: %d without solution_md: %s" % (len(no_solution), ", ".join(no_solution)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
