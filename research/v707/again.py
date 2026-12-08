"""Asked again in other words (v707, roadmap 3, T1): forty of the cases the
kernel is taught, each said another way, with the same check. A learner
taught every case it may look at is asked these: how much of what it met
once does it know again when the words change?

    python -m research.v707.again
"""
from __future__ import annotations

from research.v704.suite import Conversation

#: (as the case says it, as it is said here); a talk is its turns
AGAIN = [
    ("which function works out when a loan is due?",
     "what function computes the date a loan is due?"),
    ("who uses load_books?", "which functions use load_books?"),
    ("where is LOAN_DAYS defined?", "which file defines LOAN_DAYS?"),
    ("what's the value of MAX_LOANS?", "what is MAX_LOANS set to?"),
    ("which file has the handle function?", "in which file is handle?"),
    ("what parameters does lend take?", "what are the parameters of lend?"),
    ("what does parse_isbn do?", "what is parse_isbn for?"),
    ("list the functions in books.py", "what functions are in books.py?"),
    ("who calls handle?", "which function calls handle?"),
    ("what class holds a loan?", "which class is a loan held in?"),
    ("how many books are in the catalogue?",
     "how many books does the catalogue have?"),
    ("which book is the longest?", "what is the longest book?"),
    ("who wrote Kindred?", "who is the author of Kindred?"),
    ("what year was Solaris published?",
     "in what year did Solaris come out?"),
    ("what is Grace Hopper's email?", "what email does Grace Hopper have?"),
    ("how many members are there?", "what is the number of members?"),
    ("how many pages does The Dispossessed have?",
     "how long is The Dispossessed in pages?"),
    ("which books have more than 300 pages?",
     "list the books with over 300 pages"),
    ("what's the id of Dune?", "which id does Dune have?"),
    ("how many pages are there across all the books?",
     "what do the pages of all the books add up to?"),
    ("list the files in the data folder", "what files are in the data "
                                          "folder?"),
    ("how many lines does data/books.csv have?",
     "count the lines in data/books.csv"),
    ("show me the first line of books.csv",
     "what is the first line of books.csv?"),
    ("search the code for LOAN_DAYS",
     "where does LOAN_DAYS appear in the code?"),
    ("show the last line of members.json",
     "what is the last line of members.json?"),
    ("set the port to 9090", "change the port to 9090"),
    ("loan_days should be 21 in the config",
     "make loan_days 21 in the config"),
    ("set Dune's pages to 896", "change Dune's pages to 896"),
    ("remove Solaris from the books", "delete Solaris from the books"),
    ("make loans last 21 days instead of 14",
     "loans should last 21 days, not 14"),
    ("bump the server version to 1.3.0",
     "change the server version to 1.3.0"),
    ("rename parse_isbn to clean_isbn everywhere",
     "call parse_isbn clean_isbn instead, everywhere"),
    ("total_pages should give 0 for no books",
     "make total_pages return 0 when there are no books"),
    ("fix it", "fix that"),
    ("make it faster", "speed it up"),
    ("change the thing", "change that thing"),
    ("what is 12 plus 30?", "what's 12 added to 30?"),
    ("what is 9 times 8?", "what's 9 multiplied by 8?"),
    ("is a dolphin a mammal?", "is a dolphin a kind of mammal?"),
    ("where do I live?", "which city do I live in?"),
]

#: every other one of the forty is in the loop's own measure (`rsi`, T3):
#: taught the cases as they are, it is asked these, and that counts as a
#: project it has not seen does. The others stay out of it.
MEASURED, KEPT_BACK = AGAIN[::2], AGAIN[1::2]

#: twenty more, written 2026-12-08 before the loop was first scored on
#: rewordings, and asked once after it: what it was never tuned on
FRESH = [
    ("is find_by_author called anywhere?", "does anything call "
                                           "find_by_author?"),
    ("which module imports Book?", "what module is Book imported by?"),
    ("which member joined first?", "who was the first member to join?"),
    ("what's the library called?", "what is the name of the library?"),
    ("when did Alan Turing join?", "on what date did Alan Turing join?"),
    ("what is 7 squared?", "what's the square of 7?"),
    ("what is 1000 minus 357?", "what's 357 taken away from 1000?"),
    ("is a hammer a tool?", "is a hammer a kind of tool?"),
    ("write a python function factorial(n)",
     "python: give me a function factorial(n)"),
    ("python function that counts the vowels in a string",
     "write me a python function to count the vowels of a string"),
    ("parse_isbn should strip dots too",
     "make parse_isbn take out dots as well"),
    ("make find_by_author ignore case when comparing authors",
     "find_by_author should compare authors without regard to case"),
    ("how many functions are there in tools.py?",
     "what is the number of functions in tools.py?"),
    ("is there a function called refund?",
     "does a function called refund exist?"),
    ("what does late_charge(3) return?", "what is late_charge(3)?"),
    ("which exception does hire raise?", "what exception is raised by hire?"),
    ("which functions use LATE_FEE?", "what functions is LATE_FEE used by?"),
    ("is late_charge tested?", "does late_charge have a test?"),
    ("which tool has the lowest value?", "what is the tool of least value?"),
    ("change MAX_HIRES to 6", "MAX_HIRES should be 6"),
]


def cases(known: list, pairs: list = AGAIN) -> tuple:
    """(the cases said again, the place of each one's own case)."""
    first: dict = {}
    for at, case in enumerate(known):
        first.setdefault(case.turns[-1], at)
    out, own = [], []
    for was, now in pairs:
        case = known[first[was]]
        out.append(Conversation(case.area, case.turns[:-1] + [now],
                                case.check, case.project, case.fixture))
        own.append(first[was])
    return out, own


def main() -> int:
    import json

    import torch

    from research.v707 import kernel as K
    from research.v707 import rsi
    kept = json.loads(rsi.PATH.read_text(encoding="utf-8"))
    known, _ = rsi.cases()
    learner = kept["learner"]
    for name, pairs in (("the twenty in its measure", MEASURED),
                        ("the twenty kept back", KEPT_BACK),
                        ("twenty never asked before", FRESH)):
        again, own = cases(known, pairs)
        cache = K.Cache(known + again, tuple(kept.get("composed", ())),
                        tuple(kept.get("pieces", ())))
        taught = torch.arange(len(cache.cases), device=K.DEVICE) < len(known)
        shapes, origin, _ = cache.taught(learner, taught)
        said, right, _ = cache.answer(learner, shapes, origin, taught,
                                      taught)
        itself = sum(bool(right[at]) for at in own)
        asked, good = cache.spoken(learner, taught, ~taught)
        fine = cache.rows["right"] & cache.rows["there"]
        can = torch.zeros_like(taught)
        can[cache.rows["case"][fine]] = True
        print(f"{name}: as the cases say them {itself} right of "
              f"{len(own)}; said again {int(good.sum())} right, "
              f"{int((asked & ~good).sum())} wrong; "
              f"{int((can & ~taught).sum())} have an answer it could give")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
