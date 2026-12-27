"""Fixed virtual ticks, independent of elapsed wall time.

Read numeric settings as decimal values. Duration must be a positive whole
multiple of step. Capture at zero, then on the first tick at or after each
periodic deadline. Detection precedes depth on ties. Deliver on the first
tick at or after actual capture plus latency, in the same sensor order.
The final tick includes captures and deliveries, but requests no command.
Discard pending measurements beyond it when resetting the episode.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from hashlib import blake2b
from itertools import count
from math import ceil, isfinite
from typing import Literal, final, override

from robocell_lite.contracts import Camera, Run, Schedule

Sensor = Literal["detection", "depth"]
Due = tuple[Sensor, float]
Tick = tuple[float, tuple[Due, ...], bool]
Episode = tuple[Iterator[Tick], Iterator[float]]
_MULTIPLE = "run.duration must be a positive whole multiple of run.step"


@final
@dataclass(frozen=True, slots=True)
class _Period:
    """Exact ratio of captures to ticks, with latency rounded up once."""

    _sensor: Sensor
    _rate: Fraction
    _delay: int

    def __call__(self, index: int, step: Fraction) -> Iterator[Due]:
        count = index * self._rate.numerator
        previous = count - self._rate.numerator
        if count // self._rate.denominator > previous // self._rate.denominator:
            delivery = index + self._delay
            yield self._sensor, delivery * step.numerator / step.denominator


@final
@dataclass(frozen=True, slots=True)
class _Sampling:
    """Resolve each sensor's capture period and delivery deadline."""

    _step: Fraction

    def __call__(self, sensor: Sensor, schedule: Schedule) -> _Period:
        if not isfinite(schedule()["rate"]) or schedule()["rate"] <= 0:
            message = f"{sensor}.rate must be finite and positive"
            raise ValueError(message)
        rate = Fraction(str(schedule()["rate"])) * self._step
        if rate > 1:
            message = f"{sensor}.rate exceeds one capture per tick"
            raise ValueError(message)
        if not isfinite(schedule()["latency"]) or schedule()["latency"] < 0:
            message = f"{sensor}.latency must be finite and nonnegative"
            raise ValueError(message)
        return _Period(
            sensor,
            rate,
            ceil(Fraction(str(schedule()["latency"])) / self._step),
        )


@final
@dataclass(frozen=True, slots=True)
class _Ticks(Iterable[Tick]):
    """Order simultaneous captures by sensor through the final tick."""

    _step: Fraction
    _last: int
    _periods: tuple[_Period, ...]

    @override
    def __iter__(self) -> Iterator[Tick]:
        step = self._step
        for index in range(self._last + 1):
            captures = tuple(d for p in self._periods for d in p(index, step))
            time = index * step.numerator / step.denominator
            yield time, captures, index == self._last


@final
@dataclass(frozen=True, slots=True)
class _Duration:
    """Resolve the terminal tick without rounding decimal settings."""

    _run: Run

    def __call__(self) -> tuple[Fraction, int]:
        if not isfinite(self._run()["step"]) or self._run()["step"] <= 0:
            message = "run.step must be finite and positive"
            raise ValueError(message)
        if (
            not isfinite(self._run()["duration"])
            or self._run()["duration"] <= 0
        ):
            message = "run.duration must be finite and positive"
            raise ValueError(message)
        step = Fraction(str(self._run()["step"]))
        last = Fraction(str(self._run()["duration"])) / step
        if last.denominator != 1:
            raise ValueError(_MULTIPLE)
        return step, last.numerator


@final
@dataclass(frozen=True, slots=True)
class _Draws(Iterable[float]):
    """Derive 53-bit fractions from independent seed and draw indices."""

    _seed: int

    @override
    def __iter__(self) -> Iterator[float]:
        for index in count():
            payload = f"{self._seed}:{index}".encode("ascii")
            digest = blake2b(payload, digest_size=8).digest()
            yield (int.from_bytes(digest) >> 11) / 2**53


@final
@dataclass(frozen=True, slots=True)
class _Reset:
    """Restart at time zero with a fresh stream seeded from the run."""

    _stream: type[_Draws]

    def __call__(self, run: Run, camera: Camera) -> Episode:
        step, last = _Duration(run)()
        sampling = _Sampling(step)
        periods = (
            sampling("detection", camera()["detection"]),
            sampling("depth", camera()["depth"]),
        )
        ticks = _Ticks(step, last, periods)
        return iter(ticks), iter(self._stream(run()["seed"]))


reset = _Reset(_Draws)
