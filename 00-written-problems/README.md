# 00-written-problems

A durable, drillable bank of ONIA written questions, migrated from the loose
`question-bank/` data. One JSON record per line in
`questions.jsonl`; `validate.py` checks it and `build.py` renders it.

## Files

| Path | Role |
|------|------|
| `questions.jsonl` | The bank: one JSON object per line, UTF-8, LF endings. |
| `validate.py` | Stdlib schema + consistency check (accepts an optional path). Exit 0 means valid. |
| `build.py` | Renders `questions.jsonl` into `exam.md`. |
| `exam.md` | **Generated** - do not edit; run `build.py`. |
| `site/` | Dynamic viewer (`index.html`, `app.js`, `style.css`); reads the JSONL at runtime, no build step. |
| `pending/questions.new.jsonl` | 20 generated ONIA-format items awaiting human review; not part of the bank. |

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
| `dissertation` | string | Model justification of the chosen alternative. Required (non-empty). |
| `solution_md` | string | Explanation / resolution text. Required (non-empty). |
| `points` | int or null | Points for the item (10 in the source). |
| `difficulty` | string or null | Not derivable from the source; `null` for a human to fill. |
| `source` | string | Provenance of the migrated item (original question bank file and exam section). |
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
python 00-written-problems/build.py      # writes exam.md
```

Both scripts resolve paths relative to their own file, so they work from any
working directory.

## Dynamic site (`site/`)

`site/` is a static, build-free viewer: `index.html` + `app.js` + `style.css`,
vanilla JS and no external assets. At load time it `fetch`es
`../questions.jsonl` and renders the bank with filters (eixo, type, difficulty,
phase, free-text search), an item detail with a reveal button, and a quiz mode
whose progress is kept in `localStorage`. If `questions.jsonl` cannot be
fetched it falls back to `../pending/questions.new.jsonl` and shows a banner
with the loaded file. The JSONL stays the single source of truth; nothing is
copied into `site/`.

Browsers block `fetch` of local files over `file://`, so serve the folder:

```sh
python -m http.server 8000
# then open http://localhost:8000/00-written-problems/site/
```

### GitHub Pages

1. Push to `main`.
2. Repo Settings -> Pages -> "Deploy from a branch", branch `main`, folder `/ (root)`.
3. Open `https://<user>.github.io/<repo>/00-written-problems/site/`.

Pages must serve the whole repository from the root (not just `site/`) so the
relative `../questions.jsonl` fetch resolves.

## Migration notes

- Text is UTF-8 with `\r` stripped and a conservative mojibake repair (no
  mojibake remained after the move). A lossless check confirmed every word of
  the original statement survives in `prompt_md` + `choices`.
- `type`: `mc` when the statement has at least three A-E alternatives; else
  `code_reading` for code; else `practical` when it has concrete computation
  (formulas, tables, "calcule/determine/..."), otherwise `dissertation`.
  The source `type` labels were unreliable and were not trusted.
- `eixo`: keyword scoring over the eight axis descriptions from the ONIA
  syllabus (OCR text). It is a first pass for human review, not ground truth.
- `solution_md`/`answer` come from the original exam material only when its section
  actually matches the `questions.json` statement (text similarity >= 0.5).
  13 items had a mismatched section and were left without a solution.
- `phase`, `difficulty` are `null`: the source does not contain them.
- `dissertation` and `solution_md` are required: the bank was completed by authoring the
  missing text from each item's own choices and remaining solution. Records whose
  content was rewritten or completed carry the `authored` tag for human review
  (`onia-q060`, `onia-q062`, `onia-q070`, `onia-q089`).
- `onia-q070`: the source resolution cited "alternativa E", but the item only has
  A-D. The correct interpretation of IDF is alternative B, adopted as the answer;
  the dissertation records this consistency fix.
