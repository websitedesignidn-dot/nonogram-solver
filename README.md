# Nonogram Solver — make.fun entry

Original solver for the make.fun bounty `nonogram-solver-01-run-20261202`
($150, 50 paid places). One program, `main.ts` (Node 22, TypeScript
erasable syntax only, no dependencies), answers all 10 instances of a set.

## How it works

1. **Exact line solving** — each row/column is solved exactly with a
   forward/backward dynamic program over its block clues: a cell is forced
   when only one of filled/empty occurs in any placement consistent with
   the known cells.
2. **Propagation** — solved lines mark the crossing lines dirty until a
   fixpoint is reached.
3. **Search** — when propagation stalls, depth-first search with
   single-line probing at every node: every unknown cell of the most
   constrained line is tried both ways; a value that contradicts forces
   the other value. Branching tries filled first, then empty.
4. **Deterministic budget** — the search is bounded by a count of line
   solves (work units), never by the wall clock, so two executions write
   byte-identical outputs.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `<input>/<id>/puzzle.txt`, writes `<output>/<id>/solution.txt`
(`#` filled, `.` empty, one line per row).
