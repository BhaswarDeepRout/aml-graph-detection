"""Count, add up and count distinct partners over fixed trailing windows.

For a payment at minute t and a window of w minutes, only events with
t - w <= minute < t are used. Events in minute t itself never count, so the
order of rows inside a minute cannot matter.

How it works: events are sorted by one number that combines account and minute.
Two binary searches then find where a window starts and ends.
"""

import numpy as np

# Minutes since 1970 fit in 26 bits, which leaves 37 bits for the account number.
MINUTE_BITS = 26


def make_key(entity: np.ndarray, minute: np.ndarray) -> np.ndarray:
    return (entity.astype("int64") << MINUTE_BITS) + minute


class EventStream:
    """Past events per entity, for example every payment an account has sent."""

    def __init__(self, entity, minute, value=None, partner=None):
        key = make_key(entity, minute)
        order = np.argsort(key, kind="stable")
        self.key = key[order]
        if value is not None:
            # Whole cents in integers: exact, so a change elsewhere in the data
            # cannot shift a sum through rounding.
            self.running_total = np.concatenate([[0], np.cumsum(value[order])])
        if partner is not None:
            self._prepare_repeats(entity, minute, partner)

    def _prepare_repeats(self, entity, minute, partner) -> None:
        """For each event, find the previous event with the same partner."""
        order = np.lexsort((minute, partner, entity))
        e, p, m = entity[order], partner[order], minute[order]
        repeat = (e[1:] == e[:-1]) & (p[1:] == p[:-1])
        self.repeat_gap = (m[1:] - m[:-1])[repeat]
        self.repeat_key = make_key(e[1:], m[1:])[repeat]
        self.previous_key = make_key(e[:-1], m[:-1])[repeat]

    def _bounds(self, entity, minute, window):
        start = np.searchsorted(self.key, make_key(entity, minute - window))
        end = np.searchsorted(self.key, make_key(entity, minute))
        return start, end

    def count(self, entity, minute, window) -> np.ndarray:
        start, end = self._bounds(entity, minute, window)
        return end - start

    def total(self, entity, minute, window) -> np.ndarray:
        start, end = self._bounds(entity, minute, window)
        return self.running_total[end] - self.running_total[start]

    def distinct(self, entity, minute, window) -> np.ndarray:
        """Distinct partners = events minus repeats that lie fully in the window.

        A repeat lies in the window if it happened before t and the previous
        event with that partner happened at t - w or later. Gaps longer than w
        can never fit, so they are left out. For the rest, "previous event is
        before the window" implies "repeat is before t", and so the repeats
        inside are one count minus another.
        """
        short = self.repeat_gap <= window
        repeats = np.sort(self.repeat_key[short])
        previous = np.sort(self.previous_key[short])
        before_now = np.searchsorted(repeats, make_key(entity, minute))
        before_window = np.searchsorted(previous, make_key(entity, minute - window))
        return self.count(entity, minute, window) - (before_now - before_window)
