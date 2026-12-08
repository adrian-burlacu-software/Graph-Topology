# Knowing a question again (v707, roadmap 3)

Started 2026-12-08. Roadmap 2 ended on one limit: a kind of question met
once is not learnt. This roadmap measures that limit and works on it.

## T1. The measure (done)

`python -m research.v707.again`: forty of the cases the kernel is taught,
each said another way with the same check, asked of a learner taught
everything it may look at.

| | Right | Wrong |
|---|---|---|
| As the cases say them | 34 of 40 | |
| Said again in other words | 22 of 40 | 2 |
| Have an answer it could give | 36 of 40 | |

The answers are there; the question is not recognised. The kernel reads a
message by the words it shares with messages it was taught.

## T2. An encoder that reads the wording (done, not yet chosen)

The small sentence encoder (`llm/MiniLM-L6-v2`), given each message with
the project's own names and numbers left blank, as the likeness between
messages (`weigh: read`), or the greater of it and shared words (`both`).

| Likeness | Said again: right, wrong | Own score |
|---|---|---|
| Shared words (what the loop chose) | 22, 2 | 340 |
| Encoder | 29, 0 | 262 |
| The greater of the two | 29, 0 | 312 |

It recovers 7 of the 12 lost to rewording and removes both wrong answers.
It lowers the loop's own score, because that score asks about new projects
and new halves, never about new wordings, so by its own rule the loop does
not choose it. Both settings are in the menu.

## T3. Rewordings in the loop's own measure (done, kept)

Adrian's decision, 2026-12-08. Twenty of the forty (`again.MEASURED`) are
now part of the score: taught every case as it is, the learner is asked
them, weighed as an unseen project is (`--again`). The other twenty stay
out, and twenty more (`again.FRESH`) were written before the first such
run and asked once after the last.

| Run | Likeness the loop chose | Own score (new measure) | Clinic, held (36) |
|---|---|---|---|
| Build: encoder as in T2 | shared words | 367 | 22 right, 1 wrong |
| Fix: the encoder counting only for messages it reads as nearly the same (`close`, `closer`) | `close` | 391 | 25 right, 1 wrong |

By its own rule the loop now takes the encoder. Clinic rose with it, from
23 right and 2 wrong before this roadmap.

## T4. A model writes the candidate (done, taken up)

Adrian's decision, 2026-12-08: a model may write a candidate change. The
piece `write` (`pieces.py`): the code model `llm/Qwen2.5-Coder-3B-Instruct`
in 4 bits is shown the project and the message and writes the functions,
classes or constants that change, whole; each is put where the one of its
name stands. Asked for a function outside a project, it writes one. It
never decides: the case's check says whether a candidate is right, the
loop whether the piece is kept, likeness to taught messages whether it
speaks. What it writes is written once and kept
(`python -m research.v707.prewrite`, 52 minutes for 539 messages).

Three formats were tried on a handful of cases before any run of the loop:
search-and-replace blocks (3 of 17), whole files (7 of 33), whole
definitions (the one kept).

| Cases it may look at | Without `write` | With | Old system |
|---|---|---|---|
| Answered right (0 wrong) | 216 of 344 | 261 | |
| Written functions it cannot make | 20 of 20 | 0 | 16 of 20 made |
| Code changes it cannot make | 13 of 16 | 2 | 7 of 16 made |
| Data changes it cannot make | 5 of 8 | 3 | |
| Own score | 391 | 387 | |

The loop took `write` up, and 45 more cases are answered. The own score
did not rise against the run without it (387 against 391), so by this
roadmap's rule it is not shown to pay there. The reason is in the measure,
not the piece: written functions and code changes are all cases of one
project, and most of the score asks each project of a learner taught the
others, which never met such a message. It is kept on the count of cases
and on the held-out numbers below, and that is a judgement, not the rule.

## The numbers at the end

`python -m research.v707.rsi --feel --again --pieces run none ask edit
recall calc fact write` (690 s).

| | Before roadmap 3 | Now | Old system |
|---|---|---|---|
| Cases it may look at, answered right (0 wrong) | 221 of 344 | 261 | |
| Clinic, held out (36) | 23 right, 2 wrong | **26 right, 1 wrong** | 27 right |
| Rewordings kept back (20) | 10 right, 1 wrong | 11 right, 1 wrong | |
| Rewordings never asked before (20) | 2 right, 2 wrong | **10 right, 1 wrong** | |
| Ferry (36), asked a fourth time | 23 right, 1 wrong | 25 right, 1 wrong | |
| Depot (48), asked a second time | 34 right, 0 wrong | 36 right, 3 wrong | |

Read with care: the fresh rewordings include four that need `write`, which
the learner before had no way to answer (as taught it knew 10 of those
twenty cases, now 14). The kept-back twenty barely moved. Depot gained two
and now gets three wrong where it got none.

## What is still open

- Half of what it knows as taught it still does not know reworded (10 of
  14 on the fresh twenty, 11 of 17 on the kept-back).
- The measure cannot see a kind of case that only one project has. More
  projects with written-code cases, or a score by kind of case, would.
- A kind of question met once is still not learnt; the 132 core
  conversations were not asked again.
- The model's candidate is one, greedy. Several, told apart by the
  project's own tests, is the next step if code changes are to go further.
