# Design docs

One doc per implementation file, at `design/<package>/<file>.md` mirroring the
source path (`mlfs/core/optim.py` is documented in `design/core/optim.md`).

Each doc has three sections, from [`TEMPLATE.md`](TEMPLATE.md):

- **Purpose** and **Structures** (classes, data structures, interfaces),
  sketched before writing the code.
- **Code walkthrough**, added to the same doc once the code works.

There is no separate implementation spec: the files are small and modular, so
one doc per file covers both the design and how the code works. A pull
request that adds or substantially changes an implementation file should
include its doc.

## How this differs from `notes/`

| Folder | Answers | Written by |
|---|---|---|
| `notes/` | The maths: objective, gradient or update rule, convergence argument | By hand, never AI-written (see `BUILD_PLAN.md`) |
| `design/` | The code: what each file exposes and how it works | Anyone, including AI |

A design doc links to its module's note rather than repeating the derivation.

## Index

| Source file | Design doc |
|---|---|
| `mlfs/core/gradcheck.py` | [core/gradcheck.md](core/gradcheck.md) |
| `mlfs/core/optim.py` | [core/optim.md](core/optim.md) |
