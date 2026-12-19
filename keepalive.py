"""Keep a running task's execution deadline a short stall window ahead while
its work is really in progress.

A task whose worker dies, or whose result never reaches the engine, would
otherwise hold its slot until the full execution timeout (hours). Instead the
task is declared with a short timeout (`stall_s`) and, while the call runs, a
background thread extends it every `every_s` seconds so the deadline stays
`stall_s` ahead, never past `max_run_s` from the start. When the work stops
(finished, crashed, the process gone) the extensions stop, and the engine
times the run out within `stall_s` and retries it as its policy says.

`refresh(seconds)` is additive, as the engine's own refresh is: it adds that
many seconds to the current deadline. A refresh that fails (the engine away
for a moment) is tried again on the next tick with the whole gap.
Stdlib only.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional


def first_timeout(stall_s: float, max_run_s: float) -> float:
    """The execution timeout to declare: the stall window, never more than the longest run."""
    return min(stall_s, max_run_s)


class Keepalive:
    def __init__(self, refresh: Callable[[float], None], stall_s: float, max_run_s: float,
                 every_s: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.refresh, self.stall_s, self.max_run_s, self.every_s = refresh, stall_s, max_run_s, every_s
        self.clock = clock
        self.start = clock()
        self.deadline = self.start + first_timeout(stall_s, max_run_s)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def tick(self) -> float:
        """Extend the deadline to `stall_s` from now (capped). Returns the seconds added (0 when none)."""
        target = min(self.clock() + self.stall_s, self.start + self.max_run_s)
        gap = target - self.deadline
        if gap < 1:
            return 0.0
        try:
            self.refresh(gap)
        except Exception as e:  # noqa: BLE001 -- the engine away for a moment: next tick
            print(f"could not extend the run's timeout: {e}", flush=True)
            return 0.0
        self.deadline = target
        return gap

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            self.tick()

    def __enter__(self) -> "Keepalive":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
