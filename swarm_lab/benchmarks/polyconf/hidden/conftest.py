import signal

import pytest


@pytest.fixture(autouse=True)
def _no_hang():
    def stop(*_):
        raise TimeoutError("test exceeded 2 s (infinite loop?)")
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(2)
    yield
    signal.alarm(0)
