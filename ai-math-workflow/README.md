# AI-Assisted Mathematics: a Multi-Agent Workflow

A model-agnostic workflow for attacking open problems in combinatorics and number theory with several AI systems, built so that **every claim ends up checked by something other than the model that produced it**: a second model reviewing blind, a SAT certificate, or a Lean proof.

## Roles

The rules are written for roles, not for specific models. A small config maps the roles onto one, two or three subscriptions, so the same workflow runs even with a single model.

| Role | What it does | Current mapping |
| --- | --- | --- |
| **Orchestrator** | Writes the problem contract, splits the work, verifies every answer line by line, decides what to report | Claude (Claude Code) |
| **Executor** | Exact computation, exhaustive searches, Lean formalization | Codex CLI |
| **Blind reviewer / red team** | Receives only the statement and the proof, never the discussion, and tries to refute it | Codex and Gemini, independently |
| **Scout** | Harvests candidate problems from recent arXiv abstracts and filters them | Gemini (Antigravity) |

## Pipeline for one problem

1. **Is it really open?** `tools/freedom_check.py` queries the Erdős problems database, Google DeepMind's Formal Conjectures, open AI-math repositories and Mathlib, then a manual web search by title and object name. Any network error makes the verdict *doubtful*, never *free*.
2. **Problem contract.** Precise statement, conventions and edge cases, and the version intended by experts rather than only the literal one.
3. **Small cases first**, to build intuition and positive controls.
4. **Split by competence.** The executor handles what can be computed or formalized; the orchestrator works on the proof.
5. **Programs, not prose.** Exhaustive searches must first reproduce known values (`tools/certificates/search.py`). Non-existence results go through a SAT encoding with a DRAT proof checked by drat-trim (`tools/certificates/sat.sh`).
6. **Blind refutation** of the decisive step by models from two different providers.
7. **Lean 4 + Mathlib** for the central statement whenever possible: no `sorry`, standard axioms only.
8. **A label on every claim**: rigorous, conditional, plausible, or only computed.

## Results so far

- **An NP-completeness result.** For an open problem posed in a recent arXiv preprint on graph orientations, the workflow produced a polynomial reduction from 3-SAT. Both blind reviews returned *correct*, and the central equivalence is formalized in Lean 4 with no `sorry`. Details will be shared at a later stage.
- **Erdős problems.** A systematic pass over the 616 problems listed as open found no lead that was both unclaimed and tractable: most "new" observations were already in the literature. This is reported as a negative result, which is the point of the freedom check.
- **Benchmarks.** Four rounds on problems with known answers (counting, algorithms, proofs, hard olympiad-style problems) showed no measurable accuracy gain for the team over a single model, at roughly twice the time and quota. Lesson: a second model pays off as the **main executor** for Lean and exact computation and as a **blind reviewer on decisive steps**, not as a routine double-check.

## Protocol for measuring a workflow

- A workflow version is frozen once it has been run; changes create a new version.
- Benchmarks are frozen before measurement; the answer key never enters the working folder of a run.
- Runs on benchmarks are done without web access, alternating conditions (A1 C1 A2 C2) and starting from a fresh usage window.
- Each run records score, Lean-verified answers, wall time and quota used, so versions can be compared on accuracy *and* cost.

## Tools

| File | Purpose |
| --- | --- |
| `tools/freedom_check.py` | Automatic "is it still open?" check (needs an authenticated `gh` CLI and `curl`) |
| `tools/certificates/search.py` | Skeleton for exhaustive search with positive control and JSON certificate |
| `tools/certificates/sat.sh` | kissat + drat-trim wrapper recording hashes and timings |
| `tools/certificates/dimacs.py` | Tiny helper to write CNF formulas with named variables |
