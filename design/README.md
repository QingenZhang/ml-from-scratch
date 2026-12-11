# Design docs

One design doc per implementation file, written **before** the code and
finished **after** it.

## The convention

1. **Before implementing**, copy [`TEMPLATE.md`](TEMPLATE.md) to
   `design/<package>/<file>.md`, mirroring the source path. For example,
   `mlfs/core/optim.py` is designed in `design/core/optim.md`.
2. Fill in **Purpose** and **Structures**: what the file is for, and the
   classes, data structures and interfaces it will expose. This is the
   contract the code and its tests are written against.
3. **Implement** the file and its tests.
4. **After implementing**, add the **Code walkthrough** section to the same
   doc: how the code actually works, routine by routine, and anything that
   changed from the original design and why.

A pull request that adds or substantially changes an implementation file
should include its design doc.

## How this differs from `notes/`

| Folder | Answers | Written by |
|---|---|---|
| `notes/` | The maths: objective, gradient or update rule, convergence argument | By hand, never AI-written (see `BUILD_PLAN.md`) |
| `design/` | The code: what each file exposes, how its pieces fit, how it works | Anyone, including AI |

A design doc should link to its module's note rather than repeat the
derivation.

## Index

| Source file | Design doc | Walkthrough |
|---|---|---|
| `mlfs/core/gradcheck.py` | [core/gradcheck.md](core/gradcheck.md) | Done |
| `mlfs/core/optim.py` | [core/optim.md](core/optim.md) | Done |
| `mlfs/core/numerics.py` | [core/numerics.md](core/numerics.md) | Done |
| `mlfs/core/metrics.py` | [core/metrics.md](core/metrics.md) | Done |
| `mlfs/core/splits.py` | [core/splits.md](core/splits.md) | Done |
| `mlfs/core/kernels.py` | [core/kernels.md](core/kernels.md) | Done |
