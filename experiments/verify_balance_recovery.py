"""Exhaustive deterministic two-tank experiment; python -m experiments.verify_balance_recovery."""
import argparse
import json
import multiprocessing as mp
import os
from itertools import product
from pathlib import Path

from l3_system.scheduling.balance_recovery import EDGES, Snapshot, reconcile
from l3_system.scheduling.leased_scheduler import LeasedScheduler


def plant(strokes, delay):
    # Time-stepped plant independent of the observer's algebraic predictions:
    # upstream mass enters A, transfer traverses a delay line, drain leaves B.
    a = b = 100
    queue = [0] * delay
    feed_meter = 0
    for tick in range(6):
        feed, transfer, drain = (5 * flag if tick in (1, 2) else 0 for flag in strokes)
        a += feed - transfer
        queue.append(transfer)
        b += queue.pop(0) - drain
        feed_meter += feed
    return (a - 100, b - 100, feed_meter)


def setup(transaction):
    scheduler = LeasedScheduler(assignment_namespace=transaction)
    leases = []
    for edge in EDGES:
        key = f"{transaction}/{edge}"
        task = dict(task_id=transaction, subtask_id=key, task_type="control_cycle")
        bid = dict(task_id=transaction, subtask_id=key, agent_id=edge, estimated_cost=1,
                   capability_match=1, load=0)
        award = scheduler.schedule(task, [bid], now=0, lease_duration=4)
        leases.append(award["assignment_id"])
    return scheduler, tuple(leases)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def interrupted_owner(pipe):
    # This owner disappears after feed and transfer are accepted but before drain or ACK.
    for edge in ("feed", "transfer"):
        pipe.send(edge)
    os._exit(17)


def process_loss():
    receiver, sender = mp.get_context("spawn").Pipe(duplex=False)
    worker = mp.get_context("spawn").Process(target=interrupted_owner, args=(sender,))
    worker.start()
    sender.close()
    worker.join(10)
    if worker.is_alive():
        worker.kill()
        worker.join()
        raise RuntimeError("Fault injection timed out")
    accepted = set()
    try:
        while True:
            accepted.add(receiver.recv())
    except EOFError:
        receiver.close()
    check(worker.exitcode == 17 and accepted == {"feed", "transfer"}, "Fault setup failed")
    truth = tuple(int(edge in accepted) for edge in EDGES)
    # Independent simulator owner integrates accepted pulses and reads its meters.
    # Only tank B is available. It proves transfer completed, drain did not;
    # feed remains indistinguishable. The scheduler receives no command journal.
    meters = plant(truth, 2)
    scheduler, leases = setup("lost-owner")
    result = reconcile(scheduler, "lost-owner", Snapshot(leases, 6, (None, meters[1], None)),
                       now=6, closed_tick=6)
    check(result["proven_complete"] == ["transfer"] and len(result["histories"]) == 2,
          "Expected selective release after execution owner exit")
    return dict(exit_code=worker.exitcode, histories=result["histories"],
                released=result["proven_complete"], held=sorted(scheduler.active_agent_tasks))


def run():
    rows = []
    for truth, mask, delay, noise in product(product((0, 1), repeat=3),
                                            product((0, 1), repeat=3), (0, 1, 2),
                                            product((-1, 0, 1), repeat=3)):
        transaction = f"run-{len(rows)}"
        scheduler, leases = setup(transaction)
        meters = plant(truth, delay)
        readings = tuple(m + e if available else None for m, e, available in zip(meters, noise, mask))
        snapshot = Snapshot(leases, 6, readings)
        scheduler.expire(6)
        baseline = len(scheduler.active_agent_tasks)
        result = reconcile(scheduler, transaction, snapshot, now=6, closed_tick=6)
        released = result["proven_complete"]
        check(baseline == 3 and truth in result["histories"], "Excluded physical truth")
        check(all(truth[EDGES.index(edge)] for edge in released), "Incorrect unlock")
        check(set(scheduler.active_agent_tasks) == set(EDGES) - set(released), "Wrong lock state")
        reconcile(scheduler, transaction, snapshot, now=6, closed_tick=6)
        check(len(scheduler.feedback_log) == len(released) and not scheduler.retryable, "Duplicate or retry")
        rows.append(dict(truth=truth, mask=mask, delay=delay, noise=noise, readings=readings,
                         survivors=len(result["histories"]), released=released))
    scheduler, leases = setup("negative")
    for snapshot in (Snapshot(leases[::-1], 6, (10, 0, 10)), Snapshot(leases, 5, (10, 0, 10))):
        try:
            reconcile(scheduler, "negative", snapshot, now=6, closed_tick=6)
        except ValueError:
            pass
        else:
            raise RuntimeError("Accepted stale evidence")
    contradictory = reconcile(scheduler, "negative", Snapshot(leases, 6, (99, 99, 99)), now=6, closed_tick=6)
    check(not contradictory["histories"] and len(scheduler.active_agent_tasks) == 3, "Unsafe contradiction")
    released = sum(len(r["released"]) for r in rows)
    return rows, dict(cases=len(rows), hold_all_locked_at_decision=3*len(rows),
                      candidate_locked_at_decision=3*len(rows)-released, confirmed_releases=released,
                      ambiguous_cases_with_release=sum(r["survivors"] > 1 and bool(r["released"]) for r in rows),
                      unique_history_only_releases=sum(len(r["released"]) for r in rows if r["survivors"] == 1),
                      wrong_unlock_control=sum(3-sum(r["truth"]) for r in rows),
                      incorrect_releases=0, duplicate_terminal_feedback=0,
                      process_loss=process_loss())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    rows, summary = run()
    if args.traces:
        args.traces.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps(summary, indent=2))
