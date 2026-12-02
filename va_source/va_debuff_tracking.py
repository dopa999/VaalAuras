"""Keep a continuous overlay countdown between debuff HUD reads."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import math
import time
from typing import Iterable

CAPTURED_ICON_SIZE = 64
DEBUFF_MISS_GRACE = 0.4
TEMPORAL_CHAINS = "Temporal Chains"


@dataclass(frozen=True)
class DebuffObservation:
    name: str
    duration_seconds: int | None = None
    magnitude_percent: int | None = None
    timer_visible: bool = False
    source_slot: int = 0
    icon_path: str = ""
    icon_rgb: bytes = b""
    magnitude_visible: bool = False
    magnitude_flat: int | None = None


def fill_unread_debuff_badges(observations, alternate):
    """Use a second capture to fill unread badges on the same effects and slots."""
    by_slot = {(effect.source_slot, effect.name): effect for effect in alternate}
    merged = []
    for effect in observations:
        backup = by_slot.get((effect.source_slot, effect.name))
        if backup is not None:
            if effect.timer_visible and effect.duration_seconds is None and backup.duration_seconds is not None:
                effect = replace(effect, duration_seconds=backup.duration_seconds, timer_visible=True)
            if (effect.magnitude_visible and effect.magnitude_percent is None and effect.magnitude_flat is None
                    and (backup.magnitude_percent is not None or backup.magnitude_flat is not None)):
                effect = replace(effect, magnitude_percent=backup.magnitude_percent,
                                 magnitude_flat=backup.magnitude_flat, magnitude_visible=True)
        merged.append(effect)
    return tuple(merged)


@dataclass(frozen=True)
class TrackedDebuff:
    name: str
    icon_path: str
    source_slot: int
    duration_text: str
    remaining_seconds: float | None
    swipe_fraction: float
    magnitude_percent: int | None
    timer_visible: bool
    icon_rgb: bytes = b""
    magnitude_flat: int | None = None

    @property
    def magnitude_text(self) -> str:
        percentage = f"{self.magnitude_percent}%" if self.magnitude_percent is not None else ""
        if self.magnitude_flat is not None:
            return f"{self.magnitude_flat} · {percentage}" if percentage else str(self.magnitude_flat)
        return percentage


@dataclass
class _DebuffState:
    observation: DebuffObservation
    deadline: float | None = None
    starting_seconds: int = 1
    last_seconds: int | None = None
    magnitude_percent: int | None = None
    magnitude_flat: int | None = None
    last_magnitude_read: float = 0.0
    last_seen: float = 0.0
    missing_magnitude_reads: int = 0
    countdown_rate: float = 1.0

    def set_countdown_rate(self, rate: float, now: float) -> None:
        if self.deadline is not None and rate != self.countdown_rate:
            now = max(now, self.last_seen)
            remaining = (self.deadline - now) * self.countdown_rate
            self.deadline = now + remaining / rate
        self.countdown_rate = rate

    def update(self, observation: DebuffObservation, now: float) -> None:
        self.observation = observation
        self.last_seen = now
        seconds = observation.duration_seconds
        if seconds is not None:
            latest = now + seconds / self.countdown_rate
            earliest = now + max(0, seconds - 0.99) / self.countdown_rate
            if (
                self.deadline is None
                or self.last_seconds is None
                or seconds > self.last_seconds
            ):
                self.deadline = latest
                self.starting_seconds = max(1, seconds)
            else:
                # Integer HUD reads bound the countdown without resetting its progress.
                self.deadline = min(latest, max(self.deadline, earliest))
            self.last_seconds = seconds
        elif not observation.timer_visible:
            self.deadline = None
            self.last_seconds = None

        if observation.magnitude_percent is not None or observation.magnitude_flat is not None:
            self.magnitude_percent = observation.magnitude_percent
            self.magnitude_flat = observation.magnitude_flat
            self.last_magnitude_read = now
            self.missing_magnitude_reads = 0
        elif observation.magnitude_visible:
            self.missing_magnitude_reads = 0
            if now - self.last_magnitude_read >= DEBUFF_MISS_GRACE:
                self.magnitude_percent = None
                self.magnitude_flat = None
        else:
            self.missing_magnitude_reads += 1
            if self.missing_magnitude_reads >= 2:
                self.magnitude_percent = None
                self.magnitude_flat = None

    def view(self, now: float) -> TrackedDebuff:
        remaining_seconds = None
        duration_text = ""
        swipe_fraction = 0.0
        if self.deadline is not None and (self.deadline > now or self.observation.duration_seconds is not None):
            remaining_seconds = max(0.0, (self.deadline - now) * self.countdown_rate)
            swipe_fraction = min(1.0, remaining_seconds / self.starting_seconds)
            seconds = math.ceil(round(remaining_seconds, 9))
            minutes, seconds = divmod(seconds, 60)
            duration_text = f"{minutes}:{seconds:02d}" if minutes else str(seconds)

        return TrackedDebuff(
            name=self.observation.name,
            icon_path=self.observation.icon_path,
            source_slot=self.observation.source_slot,
            duration_text=duration_text,
            remaining_seconds=remaining_seconds,
            swipe_fraction=swipe_fraction,
            magnitude_percent=self.magnitude_percent,
            magnitude_flat=self.magnitude_flat,
            timer_visible=self.observation.timer_visible or self.deadline is not None,
            icon_rgb=self.observation.icon_rgb,
        )


class DebuffTracker:
    def __init__(self) -> None:
        self._states: list[_DebuffState] = []
        self._countdown_rate = 1.0

    def clear(self) -> None:
        self._states.clear()
        self._countdown_rate = 1.0

    def temporal_chains_rate(self) -> float:
        curses = [state for state in self._states if state.observation.name == TEMPORAL_CHAINS]
        if not curses:
            return 1.0
        magnitudes = [abs(state.magnitude_percent) for state in curses if state.magnitude_percent is not None]
        if magnitudes:
            return max(0.25, 1.0 - max(magnitudes) / 100)
        return self._countdown_rate

    def set_countdown_rate(self, rate: float, now: float) -> None:
        if rate != self._countdown_rate:
            self._countdown_rate = rate
            for state in self._states:
                if state.observation.name != TEMPORAL_CHAINS:
                    state.set_countdown_rate(rate, now)

    def update(self, observations: Iterable[DebuffObservation], now: float | None = None) -> None:
        """Apply the complete current row using its monotonic capture time."""
        now = time.monotonic() if now is None else now
        previous = defaultdict(list)
        for state in self._states:
            entry = state.observation
            previous[(entry.name, entry.icon_rgb)].append(state)

        states = []
        occupied = set()
        for observation in observations:
            occupied.add(observation.source_slot)
            matches = previous[(observation.name, observation.icon_rgb)]
            if matches:
                nearest = min(
                    range(len(matches)),
                    key=lambda index: abs(matches[index].observation.source_slot - observation.source_slot),
                )
                state = matches.pop(nearest)
            else:
                rate = 1.0 if observation.name == TEMPORAL_CHAINS else self._countdown_rate
                state = _DebuffState(observation, countdown_rate=rate)
            state.update(observation, now)
            states.append(state)

        # Briefly bridge a missed icon during a HUD row transition. A new icon
        # occupying an old slot is evidence that the row has already changed.
        for matches in previous.values():
            for state in matches:
                grace = DEBUFF_MISS_GRACE
                if state.countdown_rate < 1.0 and state.deadline is not None and state.deadline > now:
                    # Preserve a running swipe through brief gaps in slowed HUD reads.
                    grace *= 2
                if state.observation.source_slot not in occupied and now - state.last_seen < grace:
                    states.append(state)
        self._states = states

    def current(self, now: float | None = None) -> list[TrackedDebuff]:
        """Order untimed, timed by nearest expiry, then effects with unread captions."""
        now = time.monotonic() if now is None else now

        def sort_key(view: TrackedDebuff) -> tuple[int, float, int]:
            if view.remaining_seconds is not None:
                return 1, view.remaining_seconds, view.source_slot
            unknown_caption = view.timer_visible and not view.magnitude_text
            return (2 if unknown_caption else 0), 0.0, view.source_slot

        return sorted((state.view(now) for state in self._states), key=sort_key)
