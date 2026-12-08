import unittest
from datetime import datetime

from depot import rounds as R
from depot import vans as V


class VansTests(unittest.TestCase):
    def test_total_load(self):
        vans = [V.Van("A", "a", "x", 100, 5), V.Van("B", "b", "y", 300, 7)]
        self.assertEqual(V.total_load(vans), 400)

    def test_clean_plate(self):
        self.assertEqual(V.clean_plate("eg 7 g"), "EG7G")


class RoundsTests(unittest.TestCase):
    def test_break_ends(self):
        self.assertEqual(R.break_ends(datetime(2026, 5, 1, 9, 0)),
                         datetime(2026, 5, 1, 9, 45))


if __name__ == "__main__":
    unittest.main()
