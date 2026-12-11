# `mlfs/<package>/<file>.py`

Module: <number and name, as in BUILD_PLAN.md>
Derivation: `notes/<module>.md`

## Purpose

What this file is for, who calls it, and what is deliberately left out.

## Structures

The classes, data structures and functions the file exposes: signatures,
fields with their shapes, and the conventions callers rely on (what is
copied versus modified, what raises, losses as averages, and so on).

```python
class Thing:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Thing": ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...
```

## Code walkthrough

*Filled in once the code works.* Go routine by routine, in the order a reader
should take it: what each one does, the key lines, and why it is written that
way. Refer to functions by name rather than line number.
