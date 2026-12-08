# 02 · IOAI Problems

Competition-style problems, kept separate from the guided exercise track.

## Layout

```
02-ioai-problems/
├── problems/    one folder per problem
├── templates/   starter notebooks and shared helpers
└── vendor/      imported external problem sets
```

Each problem folder holds a notebook, its data, a grader and a hidden split:

```
problems/<problem-slug>/
├── problem.ipynb     statement, examples and the participant notebook
├── data/             public training data
├── grader.py         scoring entry point
└── hidden/           hidden evaluation split (not shipped to participants)
```

## vendor/

Imported problem sets live under `vendor/<source>/`, together with the license
note for that source. Keep the original license text and record the origin URL
and import date before adding anything.
