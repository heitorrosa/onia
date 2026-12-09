# 00-written-problems

A durable, drillable bank of ONIA written questions, migrated from the loose
`question-bank/` data. One JSON record per line in `questions.jsonl`.

## Files

| Path | Role |
|------|------|
| `questions.jsonl` | The bank: one JSON object per line, UTF-8, LF endings. |
| `site/` | Dynamic viewer (`index.html`, `app.js`, `style.css`, generated `data.js`); no build step. |

## Record schema

Every line is an object with exactly these keys:

| Field | Type | Meaning |
|-------|------|---------|
| `id` | string | Stable id, `onia-qNNN` (zero-padded, 001-100 today). |
| `eixo` | int 1-8 | ONIA thematic axis (see below). Keyword heuristic for now. |
| `prompt_md` | string | Question statement as Markdown (no choices, no heading). |
| `assets` | list of strings | Paths to images/files. Empty until assets are added. |
| `choices` | list of `{label, text}` | Alternatives. `label` is `A`-`E`. |
| `answer` | string or null | Correct choice label. `null` when not derivable from the source. |
| `dissertation` | string | Model justification of the chosen alternative. Required (non-empty). |
| `solution_md` | string | Explanation / resolution text. Required (non-empty). |
| `points` | int or null | Points for the item (10 in the source). |
| `difficulty` | string or null | Not derivable from the source; `null` for a human to fill. |
| `source` | string | Provenance of the migrated item (original question bank file and exam section). |
| `tags` | list of strings | Matched eixo keywords (heuristic), for filtering. |

Every record is a multiple-choice question (alternatives A-E) with a
dissertation justifying the chosen alternative.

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
3. Every `choices[i].label` must be unique and `answer`, if set, must be one
   of those labels.

Use a text editor or a small script; do not hand-break a JSON object across
lines. `json.dumps(rec, ensure_ascii=False)` gives the canonical one-line form.

## Dynamic site (`site/`)

`site/` is a static, build-free viewer: `index.html` + `app.js` + `style.css`,
vanilla JS and no external assets. It renders the bank with filters (eixo,
difficulty, free-text search), an item detail with a reveal button, and a quiz
mode whose progress is kept in `localStorage`. A banner shows the loaded source.

`questions.jsonl` is the single source of truth. The viewer prefers the
generated mirror `site/data.js` (`window.ONIA_QUESTIONS`), so double-clicking
`index.html` also works over `file://`; without it, it `fetch`es
`../questions.jsonl` (served mode). After bank edits, regenerate the mirror:

```sh
node 00-written-problems/site/sync-data.js
```

For the served mode (or if `data.js` is missing), serve the folder:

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
- `eixo`: keyword scoring over the eight axis descriptions from the ONIA
  syllabus (OCR text). It is a first pass for human review, not ground truth.
- `solution_md`/`answer` come from the original exam material only when its section
  actually matches the `questions.json` statement (text similarity >= 0.5).
  13 items had a mismatched section and were left without a solution.
- `difficulty` is `null`: the source does not contain it.
- `dissertation` and `solution_md` are required: the bank was completed by authoring the
  missing text from each item's own choices and remaining solution. Records whose
  content was rewritten or completed carry the `authored` tag for human review
  (`onia-q060`, `onia-q062`, `onia-q070`, `onia-q089`).
- `onia-q070`: the source resolution cited "alternativa E", but the item only has
  A-D. The correct interpretation of IDF is alternative B, adopted as the answer;
  the dissertation records this consistency fix.
