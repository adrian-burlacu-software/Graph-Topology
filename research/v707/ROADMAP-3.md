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

## Open, for Adrian

1. **What the loop is scored on.** Rewordings are not in its measure, so
   it cannot want to be robust to them. Either rewordings go into the
   measure (some of the forty, with fresh ones kept back as the check), or
   the encoder stays off.
2. **Models that make.** Roadmap 2 showed code changes and written
   functions need the editor and sketcher models. Bringing them in means a
   model writes a candidate that the case's check then accepts or rejects.
   That breaks the standing rule that no model writes a change, so it
   waits for a decision.
