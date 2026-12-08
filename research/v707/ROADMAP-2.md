# The pieces of the old system, tested one at a time (v707, roadmap 2)

Written 2026-12-08, after the feelings roadmap closed. The old system
(v689 to v706) answers more than the kernel does, but nobody knows which of
its pieces earn that. This roadmap puts each piece onto the kernel alone,
measures it, and ends with a verdict for every one: needed, redundant, or
not shown either way.

## The yardstick

The old system's last measure is on disk (`conversations-out/r1-*.jsonl`),
so no server round is needed to compare against it.

| | Old system, all models | Kernel now |
|---|---|---|
| Clinic, held out (36) | 27 right | 15 right, 2 wrong |
| Core conversations (132) | 105 right | not built for most of them |

What the kernel cannot answer today, by what the question needs (cases it
may look at, 332 in all):

| Needs | Cases | Old piece that did it |
|---|---|---|
| A change made to code or data | 32 | editor models (editor5, editor8, editor-debug) |
| General facts, maths, how-to | 40 | the graph store, maths acts, common-sense actions |
| Code written or explained | 27 | sketcher models |
| What was said earlier in the talk | 23 | events memory, follow-up reading |
| Said to be absent, or asked back about | 25 | the reader's acts, the executive |
| A function run | 9 | traces (v705) |
| A shell command | 7 | shell reader and writer |

## Rules for every step

- **One piece at a time**, added as a new kind of answer the kernel may
  learn to give. The loop decides whether to take it up; nothing is wired
  in by hand.
- **Model-free first.** Each piece is built without its language model. If
  that reaches the old system's number for its cases (within one case), the
  model is redundant. If it falls short, one attempt with the old model
  as a ranker only (it reads and ranks; it never writes a change). The
  difference is what the model is worth.
- **Budget**: one build and one fix per piece. A run is the loop, about six
  minutes. No server rounds.
- **Kept or removed** by the same rule as before: own score must rise
  against a control run without the piece, by more than run-to-run noise
  (5%, or two cases). A piece that does not is taken out and recorded.
- **Clinic** is totals only and chooses nothing. A new unseen project is
  written first (R0) and opened once, at the end.

## The steps

| Step | Piece | What is built | Test | Effort |
|---|---|---|---|---|
| **R0** | The seal | A fifth project, 36 cases across the twelve families plus 12 for facts, memory and shell. Written before anything below, not run until R10. | None; it is the final measure. | 48 cases by hand |
| **R1** | Running code | A call written in the message is run in a sandbox and its result said; an edge of a function is run on the edge. | Run and edge cases: 9 and 9 on the three projects. Old system: 3 of 3 on each in clinic. | 1 build, 2 runs |
| **R2** | Reading the message | The kernel tells messages apart by shared words. The old system's small encoder (MiniLM) is swapped in as the likeness between messages, as one more setting the loop may choose. | Own score and wrong answers, against words alone. This is the cheapest test of whether any learnt reader is needed. | 1 build, 2 runs |
| **R3** | Absent, and asking back | An answer that says a thing is not there; an answer that asks what is meant when a request cannot be placed. | Absent, unplaced and asks cases: 25. Old system: 3 of 3 on each in clinic. | 1 build, 2 runs |
| **R4** | Changes to code and data | A change as a small typed edit (set a value, rename, add a guard, edit a record), found by search and kept where the case's own check passes. No model writes it. Then, once, with editor8 ranking the candidates. | Change, code-change and data-change cases: 32. Old system: 3 of 3 change in clinic, 7 of 16 code-change in core. | 1 build, 1 fix, 4 runs |
| **R5** | Memory of the talk | What earlier turns said, as one more collection of records the queries can read. | Memory, follow and follow-up cases: 23. Old system: 1 of 3 follow in clinic, 7 of 10 follow-up in core. | 1 build, 2 runs |
| **R6** | Facts, maths, how-to | The graph store's facts as a collection of records; sums as a kind of giving over numbers written in the message. | Facts, maths and how-to cases: 40. No old number on disk for these; the control is the kernel without them. | 1 build, 1 fix, 3 runs |
| **R7** | Shell | A command put together from a short list of parts, run read-only, its output said. | Shell cases: 7 here, 15 in core where the old system had 12. | 1 build, 2 runs |
| **R8** | Writing and explaining code | The hardest to do without a model. Model-free: a function found by search over small programs, kept where it passes the case's check. Then the sketcher as ranker. | Code-make and explain cases: 27. Old system: 16 of 20 and 8 of 8. | 1 build, 1 fix, 4 runs |
| **R9** | Saying it | The kernel says bare values. The decoder is put after it. | No right answer lost; nothing else is claimed for it. | 1 build, 1 run |
| **R10** | The check at the end | The sealed project asked once; clinic totals; the 132 core conversations against the old system's 105. | Reported as it falls. | 1 run |

Total: nine builds, at most four fixes, one set of 48 cases, about 25 runs
of six minutes.

## Not tested, and why

- **Planning and the goal stack.** No case in any set needs several steps.
  It cannot be shown needed or redundant without cases written for it, so
  it is left out and marked "not shown either way".
- **The proposer transformer and editing its own weights.** New work, not
  an old piece; they wait for a third roadmap.
- **The VS Code harness and the MCP server.** They carry requests; they
  answer nothing themselves.

## What comes out at the end

One table: each old piece, the cases it was tested on, the kernel's number
with and without it, the old system's number, and a verdict. From that
follows the list of models that can go (each still asked about by name
before anything is deleted) and the list that stay.

The risk worth naming now: R4 and R8 are where the old system leaned on
its models most. If search alone cannot reach its numbers there, the
verdict will be that those models are needed, and the roadmap will say by
how many cases.
