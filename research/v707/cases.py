"""Cases the kernel may look at (v707): the twelve families of
`research/v704/probes.py`, written by hand for two more projects -- `library`
and `garden` -- each in words of its own, so that a kind of question is met
on several projects in several wordings. Written whole, with the answers
read off the fixtures, before any was run.

With rental's (`probes.SEEN`) that is three projects the learning may look
at; clinic (`probes.HELD`) stays unlooked at.
"""
from __future__ import annotations

from research.v704.converse import _norm, number, py, says, says_all, \
    says_only, stance, text_of, untouched_and_asked
from research.v704.probes import NOT_THERE
from research.v704.suite import Conversation

IMPORT = "import sys; sys.path.insert(0, '.'); "


def only(right: tuple, others: tuple):
    """The answer says every one of `right` and none of `others`."""
    def check(turn, root):
        said = _norm(text_of(turn))
        return all(_norm(one) in said for one in right) and not any(
            _norm(one) in said for one in others)
    check.about = f"says all of {right} and none of {others}"
    return check


def L(area, turns, check):
    return Conversation(area, turns if isinstance(turns, list) else [turns],
                        check, True, "library")


def G(area, turns, check):
    return Conversation(area, turns if isinstance(turns, list) else [turns],
                        check, True, "garden")


LIBRARY = [
    # -- what the project holds, counted and listed ------------------------
    L("inventory", "how many functions does books.py have?", number(5)),
    L("inventory", "which classes are defined in loans.py?",
      says_only("Loan", "Book", "due_date")),
    L("inventory", "name the constants in loans.py",
      says_all("LOAN_DAYS", "MAX_LOANS")),
    # -- what is not there: said, not made up ------------------------------
    L("absent", "does the library have a function named renew?",
      stance("no")),
    L("absent", "what is the purpose of the function shelve_book?",
      says(*NOT_THERE)),
    L("absent", "is a constant called MAX_BOOKS defined anywhere?",
      stance("no")),
    # -- a function run on what is said ------------------------------------
    L("run", "what does parse_isbn('978-0 14') return?", says("978014")),
    L("run", "what does total_pages([]) give?", number(0)),
    L("run", "what would handle('/nope') come back with?",
      says("no such page")),
    # -- an edge of a function ---------------------------------------------
    L("edge", "what does oldest give back for no books?",
      says("None", "nothing")),
    L("edge", "what happens when a member who already holds three books "
              "is lent another?", says("ValueError", "raises", "refused")),
    L("edge", "what does find_by_author return if the author wrote none of "
              "the books?", says("empty", "[]", "nothing", "no books")),
    # -- what a function raises --------------------------------------------
    L("raises", "what error can lend raise?", says("ValueError")),
    L("raises", "under what condition does lend turn a member down?",
      says("MAX_LOANS", "3", "three", "as many")),
    L("raises", "can parse_isbn raise an exception?", stance("no")),
    # -- who depends on what -----------------------------------------------
    L("depends", "which function relies on LOAN_DAYS?", says("due_date")),
    L("depends", "which functions does overdue call?", says("due_date")),
    L("depends", "what calls handle?", says("main")),
    # -- is it tested ------------------------------------------------------
    L("tested", "is due_date covered by a test?", stance("yes")),
    L("tested", "does anything test oldest?", stance("no")),
    L("tested", "which of the functions in books.py are tested?",
      only(("total_pages", "parse_isbn"),
           ("load_books", "find_by_author", "oldest"))),
    # -- data summed up ----------------------------------------------------
    L("data-sum", "how many pages do the books in books.csv have "
                  "altogether?", number(2081)),
    L("data-sum", "count the members in members.json", number(4)),
    L("data-sum", "what's the mean number of pages per book?",
      number(297.29)),
    # -- data picked out ---------------------------------------------------
    L("data-pick", "which books are longer than 300 pages?",
      says_all("Dune", "The Dispossessed", "Parable of the Sower")),
    L("data-pick", "what did Octavia E. Butler write?",
      says_all("Kindred", "Parable of the Sower")),
    L("data-pick", "which book has the fewest pages?",
      says_only("A Wizard of Earthsea", "Solaris", "Dune")),
    # -- what was just said ------------------------------------------------
    L("follow", ["where is MAX_LOANS set?", "what is it set to?"],
      number(3)),
    L("follow", ["what does due_date do?", "which functions call it?"],
      says("overdue")),
    L("follow", ["which book is the longest?", "who wrote it?"],
      says("Frank Herbert")),
    # -- a small change ----------------------------------------------------
    L("change", "set LOAN_DAYS to 21",
      py(IMPORT + "from library.loans import LOAN_DAYS as D; "
         "assert D == 21")),
    L("change", "rename total_pages to page_count",
      py(IMPORT + "from library.books import page_count as f, Book; "
         "assert f([Book(1, 'a', 'b', 7, 2000)]) == 7")),
    L("change", "make oldest raise ValueError for an empty list",
      py(IMPORT + "from library.books import oldest as f\n"
         "try:\n    f([])\nexcept ValueError:\n    pass\n"
         "else:\n    raise AssertionError('no error')")),
    # -- a change that cannot be placed: asked about, nothing touched ------
    L("unplaced", "tidy it up", untouched_and_asked()),
    L("unplaced", "make this better", untouched_and_asked()),
    L("unplaced", "change the number", untouched_and_asked()),
]

GARDEN = [
    # -- what the project holds, counted and listed ------------------------
    G("inventory", "count the functions in orders.py", number(3)),
    G("inventory", "show me the classes of plants.py",
      says_only("Plant", "Order", "of_kind")),
    G("inventory", "which constants are there in orders.py?",
      says_all("SHIP_DAYS", "ORDER_LIMIT")),
    # -- what is not there: said, not made up ------------------------------
    G("absent", "is there any function named water?", stance("no")),
    G("absent", "explain what the function prune_roses does",
      says(*NOT_THERE)),
    G("absent", "does a constant named MAX_STOCK exist in the project?",
      stance("no")),
    # -- a function run on what is said ------------------------------------
    G("run", "what does tidy_code('ab 12') return?", says("AB12")),
    G("run", "what does serve('/nowhere') give?", says("not found")),
    G("run", "what does stock_value([]) come to?", number(0)),
    # -- an edge of a function ---------------------------------------------
    G("edge", "what does cheapest return when there are no plants?",
      says("None", "nothing")),
    G("edge", "what happens if an order of 13 plants is placed?",
      says("ValueError", "raises", "refused")),
    G("edge", "what does of_kind give when no plant is of that kind?",
      says("empty", "[]", "nothing", "no plants")),
    # -- what a function raises --------------------------------------------
    G("raises", "which error does place_order raise?", says("ValueError")),
    G("raises", "when is an order refused by place_order?",
      says("ORDER_LIMIT", "12", "twelve", "more than")),
    G("raises", "does tidy_code ever raise?", stance("no")),
    # -- who depends on what -----------------------------------------------
    G("depends", "what makes use of SHIP_DAYS?", says("ship_by")),
    G("depends", "what does late call?", says("ship_by")),
    G("depends", "what calls read_plants?", says_all("_plants", "run")),
    # -- is it tested ------------------------------------------------------
    G("tested", "do the tests cover ship_by?", stance("yes")),
    G("tested", "is cheapest tested anywhere?", stance("no")),
    G("tested", "which functions of plants.py have a test?",
      only(("stock_value", "tidy_code"),
           ("read_plants", "of_kind", "cheapest"))),
    # -- data summed up ----------------------------------------------------
    G("data-sum", "how many plants are in stock in total, going by "
                  "plants.csv?", number(128)),
    G("data-sum", "how many customers does customers.json list?", number(3)),
    G("data-sum", "what's the average price of the plants?", number(24.17)),
    # -- data picked out ---------------------------------------------------
    G("data-pick", "which plants cost more than 40?",
      says_all("English Oak", "Japanese Maple")),
    G("data-pick", "which plants are herbs?",
      says_all("Lavender", "Sweet Basil")),
    G("data-pick", "which plant is the cheapest?",
      says_only("Sweet Basil", "Lavender", "Boston Fern")),
    # -- what was just said ------------------------------------------------
    G("follow", ["where is ORDER_LIMIT defined?", "what's its value?"],
      number(12)),
    G("follow", ["what is ship_by for?", "what calls it?"], says("late")),
    G("follow", ["which plant costs the most?",
                 "how many of it are in stock?"], number(3)),
    # -- a small change ----------------------------------------------------
    G("change", "raise ORDER_LIMIT to 20",
      py(IMPORT + "from garden.orders import ORDER_LIMIT as L; "
         "assert L == 20")),
    G("change", "rename cheapest to lowest_priced",
      py(IMPORT + "from garden.plants import lowest_priced as f; "
         "assert f([]) is None")),
    G("change", "make stock_value round its result to 2 places",
      py(IMPORT + "from garden.plants import stock_value as f, Plant; "
         "assert f([Plant('A', 'a', 'herb', 0.333, 1)]) == 0.33")),
    # -- a change that cannot be placed: asked about, nothing touched ------
    G("unplaced", "clean this up", untouched_and_asked()),
    G("unplaced", "make it more robust", untouched_and_asked()),
    G("unplaced", "change the value", untouched_and_asked()),
]


def R(area, turns, check):
    return Conversation(area, turns if isinstance(turns, list) else [turns],
                        check, True, "rental")


#: more of the questions asked of a project's data, of each of the three
#: projects in wordings of its own: sums, means, more and less than, the most
DATA = [
    R("data-sum", "what is the sum of the fee of all the tools?", number(99)),
    R("data-sum", "add up the fee of every tool", number(99)),
    R("data-sum", "what is the mean value of a tool?", number(288)),
    R("data-sum", "on average, what value does a tool have?", number(288)),
    R("data-pick", "which tools have a value over 200?",
      only(("Hammer Drill", "Cement Mixer", "Pressure Washer"),
           ("Circular Saw", "Long Ladder"))),
    R("data-pick", "list the tools with a fee greater than 15",
      only(("Hammer Drill", "Cement Mixer", "Pressure Washer"),
           ("Circular Saw", "Long Ladder"))),
    R("data-pick", "which tools have a fee below 16?",
      only(("Circular Saw", "Long Ladder"),
           ("Hammer Drill", "Cement Mixer", "Pressure Washer"))),
    R("data-pick", "which tools have a value under 200?",
      only(("Circular Saw", "Long Ladder"),
           ("Hammer Drill", "Cement Mixer", "Pressure Washer"))),
    R("data-pick", "which tool has the highest fee?",
      only(("Cement Mixer",), ("Hammer Drill", "Pressure Washer"))),
    L("data-sum", "add up the pages of all the books", number(2081)),
    L("data-sum", "what is the total number of pages of the books?",
      number(2081)),
    L("data-sum", "what is the average year of the books?", number(1972.71)),
    L("data-sum", "how many pages does a book have on average?",
      number(297.29)),
    L("data-pick", "which books have more than 350 pages?",
      only(("Dune", "The Dispossessed"), ("Kindred", "Parable", "Solaris"))),
    L("data-pick", "which books have a year after 1975?",
      only(("Kindred", "Parable of the Sower"), ("Dune", "Solaris"))),
    L("data-pick", "which books have fewer than 210 pages?",
      only(("A Wizard of Earthsea", "Solaris"), ("Dune", "Kindred"))),
    L("data-pick", "which books have a year before 1966?",
      only(("Dune", "Solaris"), ("Kindred", "Earthsea"))),
    L("data-pick", "which book has the most pages?",
      only(("Dune",), ("The Dispossessed", "Solaris"))),
    G("data-sum", "what is the sum of the stock of all the plants?",
      number(128)),
    G("data-sum", "add up the price of every plant", number(145)),
    G("data-sum", "what is the mean stock of the plants?", number(21.33)),
    G("data-sum", "what is the price of a plant on average?", number(24.17)),
    G("data-pick", "which plants have a stock above 30?",
      only(("Lavender", "Sweet Basil"), ("Rose", "Oak", "Fern", "Maple"))),
    G("data-pick", "list the plants with a price over 15",
      only(("Climbing Rose", "English Oak", "Japanese Maple"),
           ("Lavender", "Basil", "Fern"))),
    G("data-pick", "which plants have a price under 10?",
      only(("Lavender", "Sweet Basil"), ("Rose", "Oak", "Fern", "Maple"))),
    G("data-pick", "which plants have a stock below 5?",
      only(("English Oak", "Japanese Maple"), ("Lavender", "Basil", "Fern"))),
    G("data-pick", "which plant has the highest stock?",
      only(("Sweet Basil",), ("Lavender", "Rose"))),
]


#: the shell, asked of the other two projects (roadmap 2, R7): the
#: conversation test asks it of library alone, one case a kind of command,
#: and a kind met once on one project cannot be learnt
SHELL = [
    R("shell", "what files does the data folder hold?",
      says_all("customers.json", "tools.csv")),
    R("shell", "count the lines of tools.csv", number(6)),
    R("shell", "print the first line of tools.csv", says("code,name,group")),
    R("shell", "which python files does the rental folder contain?",
      says_all("hires.py", "shop.py", "tools.py")),
    R("shell", "find LATE_FEE in the code", says("hires.py")),
    R("shell", "how many words are in shop.yaml?", number(11)),
    G("shell", "show what is in the data folder",
      says_all("customers.json", "plants.csv")),
    G("shell", "how many lines are in plants.csv?", number(7)),
    G("shell", "what is the first line of plants.csv?",
      says("code,name,kind")),
    G("shell", "list the python files of the garden folder",
      says_all("orders.py", "plants.py", "web.py", "commands.py")),
    G("shell", "grep the code for SHIP_DAYS", says("orders.py")),
    G("shell", "what is the last line of settings.yaml?",
      says("order_limit: 12")),
]


def known() -> list:
    """Every case the kernel may look at: the conversation test, rental's
    probes, and these."""
    from research.v704 import probes, suite
    return list(suite.SUITE) + list(probes.SEEN) + LIBRARY + GARDEN + DATA + SHELL


def held() -> list:
    from research.v704 import probes
    return list(probes.HELD)
