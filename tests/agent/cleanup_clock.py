"""Run in-memory provider cleanup tests on an isolated asyncio clock."""

from asyncio import Runner, SelectorEventLoop
from selectors import DefaultSelector, SelectorKey
from sys import version_info
from unittest import IsolatedAsyncioTestCase


class _CleanupSelector(DefaultSelector):
    """Advance to the next deadline only when no work is runnable."""

    now: float = 0.0

    def select(
        self, timeout: float | None = None
    ) -> list[tuple[SelectorKey, int]]:
        """Poll ready events and skip idle time between scheduled callbacks."""
        # asyncio passes zero while callbacks are ready. A positive timeout
        # is the remaining interval to the earliest timer on this loop.
        ready = super().select(0)
        if not ready:
            if timeout is None:
                raise AssertionError("Cleanup stalled without a pending timer")
            self.now += timeout
        return ready


class _CleanupLoop(SelectorEventLoop):
    """Use real asyncio timers with a clock independent of runner load."""

    def __init__(self) -> None:
        self._clock = _CleanupSelector()
        super().__init__(self._clock)

    def time(self) -> float:
        """Return the current simulated time in seconds."""
        return self._clock.now


class CleanupTestCase(IsolatedAsyncioTestCase):
    """Run cleanup tasks and timers without waiting for wall time.

    Use only with in-memory providers. External I/O or worker threads
    would need real time to make progress.
    """

    loop_factory = _CleanupLoop

    if version_info < (3, 13):
        # IsolatedAsyncioTestCase gained loop_factory in Python 3.13.
        def _setupAsyncioRunner(self) -> None:
            self._asyncioRunner = Runner(debug=True, loop_factory=_CleanupLoop)
