import pytest

from sigcup.core.ratelimit import KeyRateLimiter, Kind, TokenBucket


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_bucket_capacity_and_refill() -> None:
    c = Clock()
    b = TokenBucket(24, 60, clock=c)
    assert all(b.try_acquire() for _ in range(24))
    assert not b.try_acquire()
    assert b.wait_time() == pytest.approx(2.5)  # 24/min = one token per 2.5 s
    c.t += 2.5
    assert b.try_acquire()
    assert not b.try_acquire()


def test_penalize_blocks_then_refills_from_empty() -> None:
    c = Clock()
    b = TokenBucket(80, 60, clock=c)
    b.penalize(60)
    assert not b.try_acquire()
    c.t += 59.9
    assert not b.try_acquire()
    c.t += 0.1
    assert b.wait_time() == pytest.approx(0.75)  # empty bucket after the penalty
    c.t += 0.75
    assert b.try_acquire()


def test_key_limiter_kinds_and_penalty_applies_to_both() -> None:
    c = Clock()
    k = KeyRateLimiter("ops", clock=c)
    assert KeyRateLimiter.kind_for_method("get") is Kind.READ
    assert KeyRateLimiter.kind_for_method("DELETE") is Kind.WRITE
    assert k.try_acquire(Kind.READ) and k.try_acquire(Kind.WRITE)
    k.penalize()
    assert not k.try_acquire(Kind.READ) and not k.try_acquire(Kind.WRITE)


async def test_acquire_respects_max_wait() -> None:
    k = KeyRateLimiter("ops", writes_per_min=1)
    assert await k.acquire(Kind.WRITE)
    assert not await k.acquire(Kind.WRITE, max_wait_s=0.05)
