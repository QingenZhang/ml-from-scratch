# `mlfs/<package>/<file>.py`

Status: Design | Implemented | Walkthrough done
Module: <number and name, as in BUILD_PLAN.md>
Derivation: `notes/<module>.md`

## Purpose

What problem this file solves, who calls it (tests, other modules), and what
is deliberately out of scope.

## Structures

### Public interface

The functions and classes other code may use, with signatures:

```python
class Thing:
    def __init__(self, ...): ...
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Thing": ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...
```

### Classes and data structures

For each class or dataclass: its fields, their shapes and dtypes, and the
invariants that hold between calls.

### Contracts

Shapes in and out, what is copied versus modified in place, the errors raised
and when, and any conventions (for example, losses are averages, not sums).

### Dependencies

Other `mlfs` modules this file uses, and which modules are expected to use it.

## Tests

The checks decided before implementing: the numerical gradient check,
agreement with scikit-learn to a stated tolerance, and the
algorithm-specific invariant.

## Code walkthrough

*Added after implementation.*

Walk through the code routine by routine, in the order a reader should take
it. For each routine: what it does, the key lines, and why it is written that
way (numerical choices, edge cases, Python details). Refer to functions and
classes by name rather than line number, since line numbers drift.

### Changes from the design

Anything that ended up different from the Structures section above, and why.
