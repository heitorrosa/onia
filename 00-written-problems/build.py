#!/usr/bin/env python3
"""Render questions.jsonl into exam.md and exam.html (stdlib only)."""
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
JSONL = HERE / "questions.jsonl"
OUT_MD = HERE / "exam.md"
OUT_HTML = HERE / "exam.html"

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


_INLINE = [
    (re.compile(r"\*\*(.+?)\*\*", re.S), r"<strong>\1</strong>"),
    (re.compile(r"`([^`]+)`"), r"<code>\1</code>"),
]


def inline_html(text):
    text = html.escape(text)
    for pat, repl in _INLINE:
        text = pat.sub(repl, text)
    return text


def html_block(rec):
    parts = ["<section class=\"q\" id=\"%s\">" % rec["id"]]
    parts.append("<h2>%s <span class=\"meta\">Quest\u00e3o %s \u00b7 Eixo %d \u00b7 %s \u00b7 %s pts</span></h2>"
                 % (rec["id"], orig_num(rec), rec["eixo"], rec["type"],
                    rec["points"] if rec["points"] is not None else "?"))
    parts.append("<div class=\"prompt\">%s</div>" % inline_html(rec["prompt_md"]))
    if rec["choices"]:
        parts.append("<ol class=\"choices\" type=\"A\">")
        for c in rec["choices"]:
            parts.append("<li><strong>%s)</strong> %s</li>" % (c["label"], inline_html(c["text"])))
        parts.append("</ol>")
    if rec["answer"]:
        parts.append("<p class=\"answer\"><strong>Resposta:</strong> %s</p>" % html.escape(rec["answer"]))
    if rec["solution_md"]:
        parts.append("<details><summary>Resolu\u00e7\u00e3o</summary><div class=\"solution\">%s</div></details>"
                     % inline_html(rec["solution_md"]))
    parts.append("</section>")
    return "\n".join(parts)


HTML_SHELL = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ONIA Written Problems</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; color: #1a1a1a; }}
  h1 {{ border-bottom: 2px solid #333; padding-bottom: .3rem; }}
  h2 {{ font-size: 1rem; margin-top: 2rem; }}
  .meta {{ font-weight: normal; color: #666; font-size: .85rem; }}
  .prompt, .solution {{ white-space: pre-wrap; }}
  .choices {{ padding-left: 1.5rem; }}
  .choices li {{ margin: .3rem 0; }}
  .answer {{ color: #0a5; }}
  details {{ margin: .5rem 0 1rem; }}
  summary {{ cursor: pointer; color: #06c; }}
  section.q {{ border-bottom: 1px solid #ddd; padding-bottom: 1rem; }}
  code {{ background: #f2f2f2; padding: 0 .2rem; border-radius: 3px; }}
</style>
</head>
<body>
<h1>ONIA Written Problems</h1>
<p>{summary}</p>
{body}
</body>
</html>
"""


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

    body = "\n".join(html_block(rec) for rec in records)
    page = HTML_SHELL.format(summary=html.escape(summary), body=body)
    OUT_HTML.write_text("<!-- %s -->\n%s" % (GENERATED, page), encoding="utf-8")

    print("items: %d" % len(records))
    print("wrote %s" % OUT_MD.name)
    print("wrote %s" % OUT_HTML.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
