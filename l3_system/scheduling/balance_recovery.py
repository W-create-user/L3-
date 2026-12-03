"""Research coordinator for bounded, one-shot transfers in a closed two-tank fixture."""
from dataclasses import dataclass
from itertools import combinations, product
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


# Trusted deployment profiles. Each mask denotes one possible common-cause domain.
# A disagreement pattern is plausible if one domain can explain all its bits.
DOMAINS = {"isolated": (1, 2, 4, 8, 16), "shared_feed": (5, 2, 8, 16)}
PLAUSIBLE = {name: frozenset(mask for mask in range(32)
                             if any(mask & ~domain == 0 for domain in domains))
             for name, domains in DOMAINS.items()}


def _allowed(masks, channels, plausible):
    return [stroke for stroke, mismatch in zip(STROKES, masks)
            if mismatch & channels in plausible]


def minimum_witness(masks, available, edge, plausible):
    """Every incomplete counterhistory must contradict at least two selected origins."""
    alternatives = [mask for stroke, mask in zip(STROKES, masks) if stroke[edge] < DOSE]
    indices = [i for i in range(len(METER_NAMES)) if available & (1 << i)]
    for size in range(2, len(indices) + 1):
        for subset in combinations(indices, size):
            selected = sum(1 << i for i in subset)
            if all(mask & selected not in plausible for mask in alternatives):
                return list(subset)
    raise ValueError("Completion lacks a sufficient witness")


def verify_witness(snapshot, barrier, proof, *, layout="shared_feed"):
    """Replay against authoritative full snapshot; subset alone cannot establish consistency."""
    if not isinstance(proof, dict) or layout not in PLAUSIBLE:
        return False
    if (proof.get("model") != "MB2/2" or proof.get("layout") != layout
            or proof.get("edge") not in EDGES or proof.get("leases") != list(snapshot.leases)
            or barrier.leases != snapshot.leases or not proof.get("tick") == snapshot.end_tick == barrier.tick
            or barrier.old_commands_fenced is not True or barrier.queue_empty is not True):
        return False
    edge = EDGES.index(proof["edge"])
    indices = proof.get("channels")
    if (not isinstance(indices, list) or not indices or any(type(i) is not int or not 0 <= i < len(METER_NAMES) for i in indices)
            or len(set(indices)) != len(indices)):
        return False
    if any(snapshot.readings[i] is None for i in indices):
        return False
    masks = _fault_masks(snapshot.readings)
    selected = sum(1 << i for i in indices)
    return (any(m in PLAUSIBLE[layout] for m in masks)
            and all(h[edge] == DOSE for h in _allowed(masks, selected, PLAUSIBLE[layout])))


def reconcile_bounded(scheduler, task_id, snapshot, *, now, barrier, layout="shared_feed"):
    awards = _validate_window(scheduler, task_id, snapshot, now, barrier.tick)
    if barrier.leases != snapshot.leases:
        raise ValueError("Barrier belongs to another operation")
    if barrier.old_commands_fenced is not True or barrier.queue_empty is not True:
        return dict(status="unsettled", histories=[], proven_complete=[], witnesses=[])
    masks = _fault_masks(snapshot.readings)
    available = sum(1 << i for i, v in enumerate(snapshot.readings) if v is not None)
    plausible = PLAUSIBLE[layout]
    histories = _allowed(masks, available, plausible)
    proven = [i for i in range(3) if histories and all(h[i] == DOSE for h in histories)]
    proofs = [dict(model="MB2/2", layout=layout, leases=list(snapshot.leases), tick=snapshot.end_tick,
                   edge=EDGES[i], channels=minimum_witness(masks, available, i, plausible)) for i in proven]
    if not all(verify_witness(snapshot, barrier, proof, layout=layout) for proof in proofs):
        raise ValueError("Completion evidence failed replay")
    _release(scheduler, awards, proven, now)
    return dict(status="consistent" if histories else "contradiction",
                histories=histories, proven_complete=[EDGES[i] for i in proven], witnesses=proofs)
