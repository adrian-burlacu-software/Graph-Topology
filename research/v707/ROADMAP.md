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

## The five steps, as they fell (2026-12-08)

| Step | What was built | Against its control | Verdict |
|---|---|---|---|
| **F3. Doubt acts** | Each taught case is asked as if it had not been taught; a way that would then have spoken wrongly must be surer, by how often. | Own score 198 against 191; wrong per split 1.15 against 2.0, right 17.54 against 18.69. | Kept by the loop's own rule (score). It did not meet the test as I wrote it: right answers fell too. |
| **F4. Curiosity pays or goes** | The first change of a leap is a kind the curious cases are made of. | At the settled learner: 1 better leap of 150 against 0 by chance. At the start: 76 against 60, best 99 against 81. | Kept for leaps. Its ordering of single changes bought nothing (205 s against 200 s) and is taken out. |
| **F5. Boredom saves work** | After 100 pairs or leaps in a row that are no better, it stops trying them. Not the per-case form first planned: a case's rows are needed to teach from, so asking it less saves nothing. | 341 s against 393 s (13%), same final learner. | Kept. The bar was first 30%; Adrian set it at 5%. |
| **F6. Composing what was not written** | Kinds as pairs: what a word may be (plain word, written name, value, number) with what is asked of a field (has, starts). | It composed `word-has` and `word-starts` (3 and 2 frustrated cases, by luck: "is the sun a star?"). The loop took up neither; score unchanged at 206. | Failed, taken out. The limit of this design: it chooses among kinds it is given, and does not invent ones that pay. |
| **F7. The check at the end** | `fixtures/ferry`, 36 cases, written before the last runs and asked once (`python -m research.v707.fresh`). | 6 right, 0 wrong as it started; **13 right, 2 wrong** as it made itself. 12 of the 36 no query of its language answers. | Reported as it fell. |

## The three numbers

| | Starting learner | The learner it made of itself |
|---|---|---|
| Own score | 61 | 206 |
| Cases it may look at, answered right (0 wrong) | 33 | 136 |
| Clinic, held out (36) | 6 right, 0 wrong | 15 right, 2 wrong |
| Ferry, never seen (36) | 6 right, 0 wrong | 13 right, 2 wrong |

The whole run is 344 s. Clinic and ferry agree: the gain is general, about
a third of a new project's questions answered where a sixth were, and wrong
answers have appeared with it (none to 2 of 36). A third of a project's
questions (changes, running a function, what cannot be placed) are outside
what queries can say at all.

What the feelings ended as: curiosity builds leaps; frustration composes
kinds from a short list; doubt makes a way surer; boredom stops a stage
that yields nothing. Satisfaction and trust do nothing but report.

## Not in this roadmap

Anything outside feelings: changes to code (the largest group of
frustrated cases), running functions, facts, memory of a conversation, a
trained proposer, editing its own weights. Those belong to the next
roadmap.
