"""Verify ordering and deadline behavior of the cleanup test clock."""

from asyncio import Event, get_running_loop, wait_for

from cleanup_clock import CleanupTestCase, _CleanupSelector


class CleanupClockTest(CleanupTestCase):
    """Check that runnable callbacks precede timer expiry."""

    def test_idle_without_a_deadline_reports_a_deadlock(self) -> None:
        with _CleanupSelector() as selector:
            with self.assertRaisesRegex(AssertionError, "Cleanup stalled"):
                selector.select()

    async def test_ready_work_precedes_deadlines(self) -> None:
        loop = get_running_loop()
        start = loop.time()
        event = Event()
        loop.call_soon(event.set)
        await wait_for(event.wait(), timeout=0.01)
        self.assertEqual(loop.time(), start)

    async def test_blocked_work_reaches_its_deadline(self) -> None:
        loop = get_running_loop()
        start = loop.time()
        event = Event()
        loop.call_later(4, event.set)
        with self.assertRaises(TimeoutError):
            await wait_for(event.wait(), timeout=3)
        self.assertEqual(loop.time(), start + 3)
        self.assertFalse(event.is_set())
        await event.wait()
        self.assertEqual(loop.time(), start + 4)
