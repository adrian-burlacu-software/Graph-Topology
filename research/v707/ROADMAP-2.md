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

---

# How it fell (2026-12-08)

Run: `python -m research.v707.rsi --feel --pieces run none ask edit recall
calc fact` (429 s). The pieces are in `pieces.py`; none uses a model.

## The numbers at the end

| | Kernel before roadmap 2 | Kernel now | Old system, all models |
|---|---|---|---|
| Own score | 206 | 339 | |
| Cases it may look at, answered right (0 wrong) | 136 of 332 | 221 of 344 | |
| Clinic, held out (36) | 15 right, 2 wrong | 23 right, 2 wrong | 27 right |
| Ferry (36), asked a second time | 13 right, 2 wrong | 23 right, 1 wrong | |
| Depot, sealed, asked once (48) | 7 right as it started | **34 right, 0 wrong** | |
| Core conversations (132), each asked of a learner taught the other half | | 8.5 right, 1.5 wrong | 105 right |

Depot by family (right of 3; facts, memory, shell of 4): run 3, change 3,
unplaced 3, depends 3, facts 4, memory 3, shell 3, absent 2, tested 2,
data-sum 2, data-pick 2, follow 2, edge 1, raises 1, inventory 0.

Two cautions on those numbers. Depot's wordings were written by me, close
to the wordings of the cases the kernel learns from, so it flatters; clinic
(23 against the old system's 27) is the fairer comparison. And the core
conversations show where the kernel is still far behind: they are 132
one-off questions about one project, and a learner that needs to meet a
kind of question a few times gets 8.5 of them where the old system got 105.

## Step by step

| Step | Result | Kept? |
|---|---|---|
| R0 the seal | 48 cases on `fixtures/depot`, committed before any piece | |
| R1 running code | Score 206 to 257; run 0 to 9 of 9, edge 1 to 4 of 9; clinic 15 to 18 | Kept |
| R2 encoder as likeness of messages | Best 121 against 257 with shared words | Taken out |
| R3 absent, asking back | Asking: unplaced 0 to 4 of 9, clinic 18 to 20. Absent: taken up only in the final run | Kept |
| R4 changes | change 0 to 6 of 9, code-change 1 to 2 of 16, data-change 0 of 8; clinic 20 to 22 | Kept |
| R5 memory of the talk | memory 0 to 6 of 15 (an earlier turn said back) | Kept |
| R6 facts, maths | facts 0 to 8 of 25 (WordNet is-a only), maths 0 to 3 of 15; nothing for how-to | Kept |
| R7 shell | Right candidate for 21 of 27 cases, but score 325 with it against 335 | Taken out |
| R8 writing code | 0 of 20; my table of building blocks was the cases' own answers | Taken out |
| R9 the decoder | 26 of 190 right answers lost when it rephrases them | Left off |
| R10 | The table above | |

Not done as written: the second attempts of R4 and R8 with the old model
as a ranker. Search makes a handful of candidates a case, so there is
nothing for a ranker to choose among; what is missing is candidates the
search cannot make, which is the model's job.

## Verdict for each old piece

| Old piece | Verdict | On what |
|---|---|---|
| Traces, running code | Needed, and needs no model | 9 of 9 run cases with a subprocess |
| Asking back, the executive's refusals | Needed, and needs no model | unplaced and asks, by likeness to messages it asked about before |
| Editor models (editor5, editor8, editor-debug) | Needed for anything past a set value, a rename or a guard | 2 of 16 code changes without them, 7 of 16 with |
| Events memory | Partly replaced | saying an earlier turn back gets 6 of 15; no inference (taller than, how many) |
| Graph store, maths acts, common-sense actions | Not shown either way | only WordNet is-a and plain arithmetic were tried: 8 of 25, 3 of 15, 0 of 10 how-to |
| Shell reader and writer | Not shown redundant | old system 12 of 15; the kernel could not learn when to use its shell piece |
| Sketcher models | Needed | 0 of 20 written functions without them, 16 of 20 with |
| The reader (encoder) | Not needed to tell messages apart | tested only in that role, not as the reader of acts |
| The decoder | Not needed to be right; it costs right answers | 164 of 190 survive it. It may still be wanted for how a reply reads |
| Planning, goal stack | Not shown either way | no case needs it |

No model is shown redundant in the job it does in the old system, so
this gives no new list of models to delete.

## What it says about the design

- Pieces as kinds of answer work: seven were put on, the loop took all
  seven up by its own rule, and wrong answers did not rise.
- The limit is the same every time: a kind of question met once is not
  learnt. Shell failed on it, data changes failed on it, and it is why the
  core conversations stay at 8.5 of 132.
- Open-ended making (code changes, new functions) is where the old models
  earn their place.
