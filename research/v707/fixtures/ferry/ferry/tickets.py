"""Bookings passengers make, and how long one is held unpaid."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

#: hours an unpaid booking is held
HOLD_HOURS = 24
#: the most tickets one booking may hold
FARE_CAP = 8


@dataclass
class Booking:
    passenger: str
    tickets: list = field(default_factory=list)
    made: datetime | None = None

    def size(self) -> int:
        """How many tickets the booking holds."""
        return len(self.tickets)


def expires(made: datetime) -> datetime:
    """When a booking made at `made` stops being held."""
    return made + timedelta(hours=HOLD_HOURS)


def book(passenger: str, tickets: list, bookings: list,
         made: datetime) -> Booking:
    """A new booking, refused when it holds more than FARE_CAP tickets."""
    if len(tickets) > FARE_CAP:
        raise ValueError(f"a booking holds at most {FARE_CAP} tickets")
    booking = Booking(passenger, list(tickets), made)
    bookings.append(booking)
    return booking


def lapsed(bookings: list, now: datetime) -> list:
    """The bookings no longer held."""
    return [booking for booking in bookings if expires(booking.made) < now]
