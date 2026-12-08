import unittest
from datetime import datetime

from ferry import boats as B
from ferry import tickets as T


class BoatsTests(unittest.TestCase):
    def test_total_seats(self):
        boats = [B.Boat("A", "a", "x", 10, 5), B.Boat("B", "b", "y", 30, 7)]
        self.assertEqual(B.total_seats(boats), 40)

    def test_short_code(self):
        self.assertEqual(B.short_code("F-0 9"), "f09")


class TicketsTests(unittest.TestCase):
    def test_expires(self):
        self.assertEqual(T.expires(datetime(2026, 5, 1, 9)),
                         datetime(2026, 5, 2, 9))


if __name__ == "__main__":
    unittest.main()
