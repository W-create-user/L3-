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
    return {"histories": histories, "proven_complete": [EDGES[i] for i in proven]}
