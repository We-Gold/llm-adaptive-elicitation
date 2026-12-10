import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, astuple, dataclass, fields


@dataclass
class Cost:
    """The LLM work done over some span: prompts, forward calls, tokens and wall-clock time."""

    passes: int = 0          # prompts run through the LLM
    batches: int = 0         # forward calls
    padded_tokens: int = 0   # tokens the GPU computes, padding included: what runtime tracks
    tokens: int = 0          # tokens without padding
    seconds: float = 0.0     # wall-clock time (set by measure(); the meter itself doesn't time batches)

    def __add__(self, other: "Cost") -> "Cost":
        """Return the field-by-field sum of two costs."""
        return Cost(*(a + b for a, b in zip(astuple(self), astuple(other))))

    def __sub__(self, other: "Cost") -> "Cost":
        """Return the field-by-field difference of two costs."""
        return Cost(*(a - b for a, b in zip(astuple(self), astuple(other))))

    def as_dict(self) -> dict:
        """Return the cost as a dict for JSON output, with seconds rounded to milliseconds."""
        return {**asdict(self), "seconds": round(self.seconds, 3)}


class Meter:
    """Running totals of the LLM work done in this process."""

    def __init__(self):
        self.total = Cost()

    def add_batch(self, n_prompts: int, padded_tokens: int, tokens: int) -> None:
        """Count one forward call over n_prompts prompts."""
        self.total += Cost(n_prompts, 1, padded_tokens, tokens)

    @contextmanager
    def measure(self) -> Iterator[Cost]:
        """Yield a Cost that, once the block exits, holds the LLM work done and the wall time spent inside it."""

        cost, before, start = Cost(), self.total, time.perf_counter()

        try:
            yield cost
        finally:
            # Copy the work done inside the block into the yielded cost, in place
            spent = self.total - before

            # Fill the yielded cost field by field, so the caller's reference sees the totals
            for field in fields(Cost):
                setattr(cost, field.name, getattr(spent, field.name))

            cost.seconds = time.perf_counter() - start


METER = Meter()
