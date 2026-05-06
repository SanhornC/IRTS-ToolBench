from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import threading


class SeededMixin:
    def _init_seed_state(self) -> None:
        self._thread_state = threading.local()

    @contextmanager
    def use_seed(self, seed: int) -> Iterator[None]:
        had_previous_seed = hasattr(self._thread_state, "seed")
        previous_seed = getattr(self._thread_state, "seed", None)
        self._thread_state.seed = seed
        try:
            yield
        finally:
            if had_previous_seed:
                self._thread_state.seed = previous_seed
            else:
                delattr(self._thread_state, "seed")

    def current_seed(self, default: int) -> int:
        return int(getattr(self._thread_state, "seed", default))
