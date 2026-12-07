"""v706: what it feels about its own design -- a hexagonal grid of feeling,
a ledger that only grows, and wants. No model runs; the real ledger is never
written."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from research.v706 import feeling, synth, ways
from research.v706 import queries as Q

RENTAL = Path(__file__).resolve().parents[1] / "v704" / "fixtures" / "rental"

WAY = {"from": "symbols", "steps": [["use", "kind_file"]],
       "give": ["list", "name"], "learnt from": "list the classes in a.py",
       "fixture": "rental"}
FOUND = {"ways": [WAY], "library": {"kind_file": {"steps": [
    ["is", "kind", "?"], ["is", "file", "?"]]}}}


class GridTests(unittest.TestCase):
    def test_a_move_keeps_the_three_summing_to_nothing(self):
        cell = feeling.MIDDLE
        for name in feeling.FEELINGS:
            cell = feeling.moved(cell, name, 3)
            self.assertEqual(sum(cell), 0)
        # once round the ring is back in the middle
        self.assertEqual(cell, feeling.MIDDLE)

    def test_each_feeling_faces_its_opposite(self):
        for one, other in (("satisfaction", "doubt"),
                           ("curiosity", "boredom"),
                           ("frustration", "trust")):
            cell = feeling.moved(feeling.moved(feeling.MIDDLE, one), other)
            self.assertEqual(cell, feeling.MIDDLE)

    def test_valence_and_arousal_are_read_off_the_cell(self):
        signs = {"satisfaction": (1, 0), "curiosity": (1, 1),
                 "frustration": (-1, 1), "doubt": (-1, 0),
                 "boredom": (-1, -1), "trust": (1, -1)}
        for name, (good, awake) in signs.items():
            cell = feeling.moved(feeling.MIDDLE, name, 2)
            self.assertEqual(feeling.felt_as(cell), name)
            self.assertEqual(feeling.ring(cell), 2)
            self.assertEqual((feeling.valence(cell) > 0) -
                             (feeling.valence(cell) < 0), good)
            self.assertEqual((feeling.arousal(cell) > 0) -
                             (feeling.arousal(cell) < 0), awake)
        self.assertIsNone(feeling.felt_as(feeling.MIDDLE))

    def test_how_far_two_cells_are(self):
        glad = feeling.moved(feeling.MIDDLE, "satisfaction", 2)
        stuck = feeling.moved(feeling.MIDDLE, "frustration", 2)
        self.assertEqual(feeling.distance(glad, stuck), 4)
        self.assertEqual(feeling.distance(
            glad, feeling.moved(feeling.MIDDLE, "curiosity", 2)), 2)

    def test_a_coarser_cell_still_sums_to_nothing(self):
        for q in range(-7, 8):
            for r in range(-7, 8):
                for by in (2, 4):
                    self.assertEqual(sum(feeling.coarse((q, r, -q - r), by)),
                                     0)
        self.assertEqual(feeling.coarse((4, -8, 4), 4), (1, -2, 1))

    def test_the_mood_of_many(self):
        glad = feeling.moved(feeling.MIDDLE, "satisfaction", 4)
        self.assertEqual(feeling.felt_as(feeling.mood([glad] * 4)),
                         "satisfaction")
        sorry = feeling.moved(feeling.MIDDLE, "doubt", 4)
        self.assertEqual(feeling.mood([glad, sorry]), feeling.MIDDLE)
        self.assertEqual(feeling.mood([]), feeling.MIDDLE)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "feelings.jsonl"
        patched = mock.patch.object(feeling, "PATH", self.path)
        patched.start()
        self.addCleanup(patched.stop)

    def round(self, report, label):
        feeling.feel(feeling.appraise(report, FOUND, label))

    def test_what_happened_is_only_added_to(self):
        self.round({"learn": {"learnt": [{"case": WAY["learnt from"]}]},
                    "kept": True, "judged": {"held": {"gained": 1, "lost": 0}}},
                   "a")
        first = self.path.read_text(encoding="utf-8")
        self.round({"learn": {"unsolved": [
            {"case": "which is the dearest?", "tried": 9,
             "unsaid": ["dearest"]}]}}, "b")
        self.assertTrue(self.path.read_text(encoding="utf-8")
                        .startswith(first))
        cells = feeling.cells()
        # learnt, met for the first time, kept, and HELD gained
        way = cells["way:list the classes in a.py"]
        self.assertGreater(feeling.valence(way), 0)
        self.assertEqual(feeling.ring(way), 3)
        self.assertIn("step:kind_file", cells)
        self.assertIn("collection:symbols", cells)
        self.assertEqual(feeling.felt_as(cells["word:dearest"]),
                         "frustration")

    def test_a_round_put_back_is_doubted_and_a_hijack_too(self):
        self.round({"learn": {"learnt": [{"case": WAY["learnt from"]}]},
                    "kept": False, "judged": {"seen": {"gained": 0,
                                                       "lost": 1}}}, "a")
        way = feeling.cells()["way:list the classes in a.py"]
        # learnt (satisfaction) and reverted (doubt) leave only its newness
        self.assertEqual(feeling.felt_as(way), "curiosity")
        self.round({"learn": {"dropped": [
            {"case": "x", "way": {**WAY, "from": "uses"},
             "costs": ["where is f?"]}]}}, "b")
        self.assertLess(feeling.valence(
            feeling.cells()["collection:uses"]), feeling.valence(
            feeling.moved(feeling.MIDDLE, "curiosity")))

    def test_right_again_is_boring_and_asked_no_more(self):
        asked = [{"way": WAY["learnt from"], "count": 40, "wrong": 0}]
        for label in "abcd":
            self.round({"asked": asked}, label)
        cells = feeling.cells()
        self.assertEqual(feeling.felt_as(cells["way:" + WAY["learnt from"]]),
                         "boredom")
        self.assertEqual(feeling.asked_of(cells)(WAY), 0)
        # ... until one of its own questions is got wrong
        for label in "efghij":
            self.round({"asked": [{**asked[0], "wrong": 3}]}, label)
        self.assertEqual(feeling.asked_of()(WAY), 2)

    def test_wants_are_the_most_strongly_felt_first(self):
        self.round({"learn": {"unsolved": [
            {"case": "c", "tried": 5, "unsaid": ["dearest"]}]}}, "a")
        self.round({"learn": {"unsolved": [
            {"case": "d", "tried": 5, "unsaid": ["dearest"]}]}}, "b")
        first = feeling.wants()[0]
        self.assertEqual((first["about"], first["want"], first["strength"]),
                         ("word:dearest", "find what it means", 2))

    def test_a_search_prefers_what_it_feels_better_about(self):
        self.round({"learn": {"learnt": [{"case": WAY["learnt from"]}]},
                    "kept": True, "judged": {}}, "a")
        prefer = feeling.prefer(library=FOUND["library"])
        good, less = prefer([WAY, {**WAY, "from": "uses", "steps": []}])
        self.assertGreater(good, less)

    def test_the_card_says_what_one_cell_at_a_time_says(self):
        import random
        chance = random.Random(706)
        events = [{"event": chance.choice(list(feeling.APPRAISED)),
                   "about": f"step:{chance.randrange(40)}"}
                  for _ in range(3000)]
        slow = feeling._one_by_one(events)
        grid = feeling.Grid.of(events)
        self.assertEqual(feeling.cells(events), slow)
        read = grid.read()
        for at, about in enumerate(grid.parts):
            cell = slow[about]
            self.assertEqual(read["feeling"][at], feeling.felt_as(cell))
            self.assertEqual(read["strength"][at], feeling.ring(cell))
            self.assertEqual(read["valence"][at], feeling.valence(cell))
            self.assertEqual(read["arousal"][at], feeling.arousal(cell))
        apart = grid.apart().tolist()
        self.assertEqual(apart[3][17], feeling.distance(
            slow[grid.parts[3]], slow[grid.parts[17]]))
        made = [[grid.parts[1], grid.parts[5], "step:never met"], []]
        self.assertEqual(grid.weighed(made), [
            feeling.valence(slow[grid.parts[1]]) +
            feeling.valence(slow[grid.parts[5]]), 0])

    def test_its_feelings_are_of_the_world_and_can_be_asked(self):
        self.round({"learn": {"learnt": [{"case": WAY["learnt from"]}]},
                    "kept": True, "judged": {}}, "a")
        world = Q.world(ways.project_of(RENTAL))
        self.assertIn({"kind_file", "symbols"} & {
            row["about"] for row in world["feelings"]}, [{"kind_file",
                                                          "symbols"}])
        case = next(one for one in feeling.questions()
                    if "kind_file" in one.turns[0])
        way, said, _ = synth.solve(
            world, case.turns[0],
            lambda text: case.check({"reply": {"text": text}}, None))
        self.assertEqual(way["from"], "feelings")
        self.assertIn(feeling.felt_as(feeling.cells()["step:kind_file"]),
                      said)

    def test_no_feelings_no_collection(self):
        self.assertNotIn("feelings", Q.world(ways.project_of(RENTAL)))


class UnsaidTests(unittest.TestCase):
    def test_the_word_that_stopped_it_is_found_by_what_it_got_past(self):
        world = {"symbols": [{"name": "hire", "kind": "function"},
                             {"name": "Tool", "kind": "class"}]}
        self.assertEqual(
            feeling.unsaid("which is the costliest function?", world,
                           ["which is the first class?"]), ["costliest"])


if __name__ == "__main__":
    unittest.main()
