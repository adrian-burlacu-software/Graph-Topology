"""The code model asked of every case there is, once (v707, roadmap 3, T4):
what it writes is kept (`state/v707-written.json`), so the loop and the
checks after it do not wait for it.

    python -m research.v707.prewrite
"""
from __future__ import annotations

import time


def main() -> int:
    from research.v707 import again, fresh, pieces, rsi, sealed
    known, held = rsi.cases()
    everything = known + held + fresh.FERRY + sealed.DEPOT + \
        again.cases(known, again.AGAIN)[0] + \
        again.cases(known, again.FRESH)[0]
    start = time.time()
    pieces.prewrite(everything)
    print(f"{len(pieces._WROTE)} answers written, "
          f"{round(time.time() - start)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
