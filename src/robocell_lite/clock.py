"""Fixed virtual ticks, independent of elapsed wall time.

Read numeric settings as decimal values. Duration must be a positive whole
multiple of step. Capture at zero, then on the first tick at or after each
periodic deadline. Detection precedes depth on ties. Deliver on the first
tick at or after actual capture plus latency, in the same sensor order.
The final tick includes captures and deliveries, but requests no command.
Discard pending measurements beyond it when resetting the episode.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite
from random import Random
from typing import Literal, final

from .contracts import Camera, Run, Schedule

type Sensor = Literal["detection", "depth"]


@final
@dataclass(frozen=True, slots=True)
class Due:
    """One capture due now and its scheduled delivery time in seconds."""

    sensor: Sensor
    delivered: float


@final
@dataclass(frozen=True, slots=True)
class Tick:
    """A simulation instant, including the terminal observation boundary."""

    time: float
    captures: tuple[Due, ...]
    finished: bool


@final
@dataclass(frozen=True, slots=True)
class Episode:
    """Independent virtual clock and random stream for one run."""

    ticks: Iterator[Tick]
    random: Random


@final
@dataclass(frozen=True, slots=True)
class _Period:
    """Exact ratio of captures to ticks, with latency rounded up once."""

    sensor: Sensor
    rate: Fraction
    delay: int

    def due(self, index: int) -> bool:
        """A deadline falls in the tick when the count of elapsed periods rises."""
        count = index * self.rate.numerator
        return (
            count // self.rate.denominator
            > (count - self.rate.numerator) // self.rate.denominator
        )


def _period(sensor: Sensor, schedule: Schedule, step: Fraction) -> _Period:
    if not isfinite(schedule.rate) or schedule.rate <= 0:
        raise ValueError(f"{sensor}.rate must be finite and positive")
    rate = Fraction(str(schedule.rate)) * step
    if rate > 1:
        raise ValueError(f"{sensor}.rate exceeds one capture per tick")
    if not isfinite(schedule.latency) or schedule.latency < 0:
        raise ValueError(f"{sensor}.latency must be finite and nonnegative")
    return _Period(sensor, rate, ceil(Fraction(str(schedule.latency)) / step))


def _ticks(step: Fraction, last: int, periods: tuple[_Period, ...]) -> Iterator[Tick]:
    def time(index: int) -> float:
        return index * step.numerator / step.denominator

    for index in range(last + 1):
        captures = tuple(
            Due(period.sensor, time(index + period.delay))
            for period in periods
            if period.due(index)
        )
        yield Tick(time(index), captures, index == last)


def reset(run: Run, camera: Camera) -> Episode:
    """Restart at time zero with a fresh stream seeded from the resolved run."""
    if not isfinite(run.step) or run.step <= 0:
        raise ValueError("run.step must be finite and positive")
    if not isfinite(run.duration) or run.duration <= 0:
        raise ValueError("run.duration must be finite and positive")
    step = Fraction(str(run.step))
    last = Fraction(str(run.duration)) / step
    if last.denominator != 1:
        raise ValueError("run.duration must be a positive whole multiple of run.step")
    periods = (
        _period("detection", camera.detection, step),
        _period("depth", camera.depth, step),
    )
    return Episode(_ticks(step, last.numerator, periods), Random(run.seed))
