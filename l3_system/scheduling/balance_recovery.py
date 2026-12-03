"""Research coordinator for bounded, one-shot transfers in a closed two-tank fixture."""
from dataclasses import dataclass
from itertools import product
from math import isfinite

from l3_system.scheduling.leased_scheduler import LeasedScheduler

EDGES = ("feed", "transfer", "drain")
CHANNELS = ("tank_a_delta", "tank_b_delta", "feed_total")
DOSE = 10  # grams per completed stroke; fixture uses integer mass units


@dataclass(frozen=True)
class Snapshot:
    # Ordered lease IDs identify this exact three-edge operation.
    leases: tuple
    end_tick: int
    readings: tuple  # integer grams, None denotes an unavailable channel


def reconcile(scheduler: LeasedScheduler, task_id, snapshot, *, now, closed_tick):
    """Single-owner call after the plant fenced the old command and transport settled.

    closed_tick is supplied by the trusted plant barrier, never by the claimant.
    The three tasks represent single doses, not a general process quality goal.
    Only proven completed doses receive terminal feedback. No action is replayed.
    """
    awards = _validate_window(scheduler, task_id, snapshot, now, closed_tick)
    readings = snapshot.readings
    if len(readings) != 3 or any(v is not None and type(v) is not int for v in readings):
        raise ValueError("Invalid meter data")
    histories = []
    for bits in product((0, 1), repeat=3):
        a, b, c = (v * DOSE for v in bits)
        predicted = (a - b, b - c, a)
        if all(v is None or abs(v - expected) <= 1 for v, expected in zip(readings, predicted)):
            histories.append(bits)
    proven = [i for i in range(3) if histories and all(h[i] for h in histories)]
    _release(scheduler, awards, proven, now)
    return {"histories": histories, "proven_complete": [EDGES[i] for i in proven]}


def _validate_window(scheduler, task_id, snapshot, now, closed_tick):
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("Missing operation identity")
    keys = [f"{task_id}/{edge}" for edge in EDGES]
    awards = [scheduler.assignments.get(key) for key in keys]
    if any(not a or a["task_id"] != task_id for a in awards):
        raise ValueError("Unknown joint operation")
    identity = tuple(a["assignment_id"] for a in awards)
    if (snapshot.leases != identity or type(closed_tick) is not int or closed_tick < 0
            or type(snapshot.end_tick) is not int or snapshot.end_tick != closed_tick
            or type(now) not in (int, float) or not isfinite(now) or not closed_tick <= now or any(now < a["lease_deadline"] for a in awards)):
        raise ValueError("Invalid fenced window or stale operation")
    return awards


def _release(scheduler, awards, proven, now):
    keys = [award["subtask_id"] for award in awards]
    identity = tuple(award["assignment_id"] for award in awards)
    # Validate the entire batch before writing any receipt. Existing conflicting
    # terminal evidence is an operator case, even when the meter appears conclusive.
    feedback = []
    for i, award in enumerate(awards):
        msg = {k: award[k] for k in ("assignment_id", "attempt", "winner_id", "task_id", "subtask_id")}
        msg.update(execution_status="completed", outcome="executed")
        previous = scheduler.receipts.get(identity[i])
        if previous and (i not in proven or previous[0] != msg):
            raise ValueError("Prior terminal evidence conflicts with snapshot")
        if not previous and scheduler.active_agent_tasks.get(award["winner_id"]) != keys[i]:
            raise ValueError("Reservation ownership changed")
        if i in proven:
            feedback.append(msg)
    for msg in feedback:
        scheduler.update_feedback(msg, now=now, reconciled=True)


# Model MB2: independent meter origins, at most one arbitrary bad channel.
# Net tank changes allow 0..2 grams loss in each tank and +/-1 g meter error.
METER_NAMES = ("tank_a_delta", "tank_b_delta", "feed_total", "transfer_total", "drain_total")
STROKES = tuple(product((0, 5, DOSE), repeat=3))


@dataclass(frozen=True)
class SettledWindow:
    """Evidence supplied by a trusted plant-side supervisor independent of B."""
    leases: tuple
    tick: int
    old_commands_fenced: bool
    queue_empty: bool


def _fault_masks(readings):
    if len(readings) != len(METER_NAMES) or any(v is not None and type(v) is not int for v in readings):
        raise ValueError("Expected five integer meter readings or None")
    masks = []
    for a, b, c in STROKES:
        mismatch = 0
        for i, (reading, prediction) in enumerate(zip(readings, (a-b, b-c, a, b, c))):
            loss = 2 if i < 2 else 0
            if reading is not None and not prediction-loss-1 <= reading <= prediction+1:
                mismatch |= 1 << i
        masks.append(mismatch)
    return masks


def _allowed(masks, channels):
    return [stroke for stroke, mismatch in zip(STROKES, masks)
            if (mismatch & channels).bit_count() <= 1]


def reconcile_bounded(scheduler, task_id, snapshot, *, now, barrier):
    awards = _validate_window(scheduler, task_id, snapshot, now, barrier.tick)
    if barrier.leases != snapshot.leases:
        raise ValueError("Barrier belongs to another operation")
    if barrier.old_commands_fenced is not True or barrier.queue_empty is not True:
        return dict(status="unsettled", histories=[], proven_complete=[])
    masks = _fault_masks(snapshot.readings)
    available = sum(1 << i for i, v in enumerate(snapshot.readings) if v is not None)
    histories = _allowed(masks, available)
    proven = [i for i in range(3) if histories and all(h[i] == DOSE for h in histories)]
    _release(scheduler, awards, proven, now)
    return dict(status="consistent" if histories else "contradiction",
                histories=histories, proven_complete=[EDGES[i] for i in proven])
