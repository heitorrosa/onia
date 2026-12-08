# 00-written-problems

A durable, drillable bank of ONIA written questions, migrated from the loose
`question-bank/` data (now `source/`). One JSON record per line in
`questions.jsonl`; `validate.py` checks it and `build.py` renders it.

## Files

| Path | Role |
|------|------|
| `questions.jsonl` | The bank: one JSON object per line, UTF-8, LF endings. |
| `validate.py` | Stdlib schema + consistency check (accepts an optional path). Exit 0 means valid. |
| `build.py` | Renders `questions.jsonl` into `exam.md` and `exam.html`. |
| `exam.md`, `exam.html` | **Generated** - do not edit; run `build.py`. |
| `pending/questions.new.jsonl` | 20 generated ONIA-format items awaiting human review; not part of the bank. |
| `source/` | Original raw material (old `question-bank/`): `questions.json`, `exam.md`, `exam.html`, `build.js`, `template.html`, `data/` PDFs and OCR text. Read-only reference. |

## Record schema

Every line is an object with exactly these keys:

| Field | Type | Meaning |
|-------|------|---------|
| `id` | string | Stable id, `onia-qNNN` (zero-padded, 001-100 today). |
| `eixo` | int 1-8 | ONIA thematic axis (see below). Keyword heuristic for now. |
| `phase` | string or null | Competition phase. `null` when the source does not say. |
| `type` | string | `mc`, `code_reading`, `practical` or `dissertation`. |
| `prompt_md` | string | Question statement as Markdown (no choices, no heading). |
| `assets` | list of strings | Paths to images/files. Empty until assets are added. |
| `choices` | list of `{label, text}` | Alternatives for `mc`; empty otherwise. `label` is `A`-`E`. |
| `answer` | string or null | Correct choice label for `mc`. `null` when not derivable from the source. |
| `rubric` | string or null | Grading rubric. `null` in the migration (none existed). |
| `solution_md` | string or null | Explanation / resolution text from `source/exam.md`. |
| `points` | int or null | Points for the item (10 in the source). |
| `difficulty` | string or null | Not derivable from the source; `null` for a human to fill. |
| `source` | string | Provenance: `source/questions.json#N; source/exam.md#Qxx`. |
| `tags` | list of strings | Matched eixo keywords (heuristic), for filtering. |

`answer` is only set when the source states it (e.g. "A alternativa B está
correta", or the "NÃO é eficaz" exception when the stem asks). Never invent an
answer: leave it `null` instead.

### The eight eixos

1. Letramento digital e pensamento computacional
2. Fundamentos da Inteligência Artificial
3. Dados: o combustível da IA
4. IA no cotidiano, aplicações e impacto social
5. Machine Learning clássico
6. Deep Learning e redes neurais
7. IA generativa, LLMs e engenharia de prompt
8. Ética, legislação e futuro do trabalho

## Add or edit a question

1. Edit or append one line in `questions.jsonl` (keep it one object per line).
   For a new item use the next free id, e.g. `onia-q101`.
2. Keep `id` unique and never reuse a retired id.
3. For `mc`, every `choices[i].label` must be unique and `answer`, if set, must
   be one of those labels.
4. Run `python validate.py` (exit 0 = valid), then `python build.py`.

Use a text editor or a small script; do not hand-break a JSON object across
lines. `json.dumps(rec, ensure_ascii=False)` gives the canonical one-line form.

## Commands

```sh
python 00-written-problems/validate.py   # exit 0 + per-type/per-eixo counts
python 00-written-problems/validate.py 00-written-problems/pending/questions.new.jsonl
python 00-written-problems/build.py      # writes exam.md and exam.html
```

Both scripts resolve paths relative to their own file, so they work from any
working directory.

## Migration notes (from `source/`)

- Text is UTF-8 with `\r` stripped and a conservative mojibake repair (no
  mojibake remained after the move). A lossless check confirmed every word of
  the original statement survives in `prompt_md` + `choices`.
- `type`: `mc` when the statement has at least three A-E alternatives; else
  `code_reading` for code; else `practical` when it has concrete computation
  (formulas, tables, "calcule/determine/..."), otherwise `dissertation`.
  The source `type` labels were unreliable and were not trusted.
- `eixo`: keyword scoring over the eight axis descriptions from
  `source/data/Syllabus_da_2_ONIA.pdf_by_PaddleOCR-VL-1.6.md`. It is a first
  pass for human review, not ground truth.
- `solution_md`/`answer` come from `source/exam.md` only when its section
  actually matches the `questions.json` statement (text similarity >= 0.5).
  13 items had a mismatched section and were left without a solution.
- `phase`, `rubric`, `difficulty` are `null`: the source does not contain them.
