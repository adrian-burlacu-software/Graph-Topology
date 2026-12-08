# Feelings in the kernel: the roadmap (v707)

Written 2026-12-08. This is the whole of the feelings work: five steps
left, each with a fixed budget and a test that decides whether it stays.
When the last one is done, feelings are finished and the next roadmap
(what is added on top) is written the same way.

## Rules for every step

- **Budget**: one build and at most one fix. A run is the loop itself
  (`python -m research.v707.rsi --feel`, about 5 minutes on the card). No
  server rounds, no language models.
- **Test**: each step names a number that must move, against a control run
  with the step switched off. If it does not move, the code is taken out
  and the step is recorded as "tried, bought nothing".
- **Never**: a feeling decides what is tried, never what is kept. The keep
  rule (own score must rise) is not touched by any step.
- **Clinic** is reported as totals only and chooses nothing.

## Where it stands

| | Starting learner | Now |
|---|---|---|
| Own score | 61 | 183 |
| Cases it may look at, answered right (0 wrong) | 33 | 135 |
| Clinic, held out (36) | 6 right, 0 wrong | 14 right, 1 wrong |

Done:

- **F1. A feeling for every case.** A cell of the hexagonal grid per case,
  on the card: satisfaction (right), doubt (wrong), curiosity (unanswered,
  but a query could), frustration (unanswered, and none could).
- **F2. Frustration composes new kinds.** The frustrated cases are worked
  out again with kinds the language does not have; a kind that answers one
  is taken in. It composed `whole` (a message names a collection itself)
  and `missing` (a message writes a name nothing has): 126 to 135 right,
  clinic 12 to 14.

Known weakness of F2: the kinds it can compose are a list of two that I
wrote. It chooses among them; it does not invent them. F6 is the one
attempt at that.

## The five steps left

| Step | What is built | Test (against the control) | Effort |
|---|---|---|---|
| **F3. Doubt acts** | A case answered wrong makes the way that answered it doubted; a doubted way must be surer than the others before it speaks. | Wrong answers per split fall below 0.85 with right answers not lower than 15.77. | 1 build, 2 runs |
| **F4. Curiosity pays or goes** | Curiosity builds the leaps of several changes at once (today 300 by chance, about 100 s of every run) out of the kinds it wants. | Same final score with at most half the changes judged in that stage. Otherwise curiosity's ordering is deleted; so far it has bought nothing (205 s against 200 s). | 1 build, 2 runs |
| **F5. Boredom saves work** | A case answered right round after round is asked less often. | Run time down by 30% or more, same final learner. | 1 build, 2 runs |
| **F6. Composing what was not written** | Kinds composed from pairs of the language's own parts (what a word may stand for, and what is done with it), not from a list. | At least one kind I did not name is composed, taken up and raises the score. If none: recorded as the limit of this design, and feelings stop here. | 1 build, 3 runs |
| **F7. The check at the end** | Nothing built. A fourth project, written fresh after everything above is frozen, is asked once. Clinic has been used as the yardstick for weeks and I have seen six of its wordings; a project nothing was tuned near is the honest measure. | Reported as it falls: right, wrong, and how many of its cases frustrate. No threshold; this is the number the confidence rests on. | 36 cases written by hand, 1 run |

Total: four builds, one set of cases, about ten runs of five minutes.

## What "confident at the end" means

After F7 there are three numbers for the whole design: own score, clinic
totals, and the fresh project. Each feeling has either moved a number in
its own test or been removed, so nothing is left in that has not paid for
itself.

## Not in this roadmap

Anything outside feelings: changes to code (the largest group of
frustrated cases), running functions, facts, memory of a conversation, a
trained proposer, editing its own weights. Those belong to the next
roadmap.
