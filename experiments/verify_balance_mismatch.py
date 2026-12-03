"""Independent tick simulation of model mismatch; see evidence/material_balance/mismatch.md."""
import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

from experiments.verify_balance_recovery import check, setup
from l3_system.scheduling.balance_recovery import EDGES, Snapshot, SettledWindow, reconcile, reconcile_bounded


def simulate(amounts, mode):
    volume = [100, 100]
    meters = [0, 0, 0]
    arrivals = []
    pending_command = False
    for tick in range(6):
        pulse = [5 if 5 * (tick-1) < amount and tick in (1, 2) else 0 for amount in amounts]
        if tick == 2 and mode == "late_command":
            pending_command = any(pulse)
            pulse = [0, 0, 0]
        feed, transfer, drain = pulse
        volume[0] += feed - transfer
        arrivals.append((tick + (5 if mode == "late_arrival" else 1), transfer))
        volume[1] += sum(q for t, q in arrivals if t == tick) - drain
        for i, value in enumerate(pulse):
            meters[i] += value
        if tick == 3 and mode == "leak":
            volume[0] -= 2
            volume[1] -= 1
        if tick in (3, 4) and mode == "compound":
            volume[1] -= 1
    queue_empty = not any(t >= 6 and q for t, q in arrivals)
    return [volume[0]-100, volume[1]-100, *meters], meters, not pending_command, queue_empty


def run(path=None):
    counts = {}
    rows = []
    for amounts, mode, failed, noise, mask in product(product((0, 5, 10), repeat=3),
            ("no_leak", "leak", "compound", "late_command", "late_arrival"),
            (None, 0, 1, 2, 3, 4), (-1, 1), (31, 7, 19)):
        raw, actual, fenced, settled = simulate(amounts, mode)
        values = tuple(v + noise + (10 if i == failed else 0) if mask & (1 << i) else None
                       for i, v in enumerate(raw))
        old, leases = setup("trial")
        nominal = reconcile(old, "trial", Snapshot(leases, 6, values[:3]), now=6, closed_tick=6)
        safe, leases = setup("trial")
        snap = Snapshot(leases, 6, values)
        barrier = SettledWindow(leases, 6, fenced, settled)
        decision = reconcile_bounded(safe, "trial", snap, now=6, barrier=barrier, layout="isolated")
        valid = {EDGES[i] for i, mass in enumerate(actual) if mass == 10 and fenced and settled}
        unlocked = set(EDGES) - safe.active_agent_tasks.keys()
        wrong = set(nominal["proven_complete"]) - valid
        check(unlocked <= valid, "Unsafe bounded release")
        if fenced and settled:
            check(tuple(actual) in decision["histories"], "Truth excluded")
        group = counts.setdefault(mode, Counter())
        group.update(cases=1, nominal_wrong=len(wrong), bounded_wrong=len(unlocked-valid),
                     bounded_unlocked=len(unlocked), baseline_correct=len(valid & set(nominal["proven_complete"])))
        same, ids = setup("trial")
        three = reconcile_bounded(same, "trial", Snapshot(ids, 6, values[:3] + (None, None)),
                                  now=6, barrier=barrier, layout="isolated")
        group.update(old_wrong_with_barrier=len(wrong) if fenced and settled else 0,
                     bounded_three_unlocked=len(three["proven_complete"]),
                     bounded_three_wrong=len(set(three["proven_complete"])-valid))
        check(set(three["proven_complete"]) <= valid, "Three-channel unsafe release")
        for proof in decision["witnesses"]:
            group.update(witnesses=1, witness_channels=len(proof["channels"]),
                         available_channels=sum(v is not None for v in values))
        rows.append(dict(amounts=amounts, mode=mode, failed=failed, noise=noise, mask=mask,
                         readings=values, truth=actual, nominal_wrong=sorted(wrong), result=decision))
    # Adversarial outside-envelope example: correlated false signals imitate a full feed.
    sched, ids = setup("common")
    bad = reconcile_bounded(sched, "common", Snapshot(ids, 6, (10, 0, 10, 0, 0)),
                            now=6, barrier=SettledWindow(ids, 6, True, True), layout="isolated")
    check("feed" in bad["proven_complete"], "Expected two-channel counterexample")
    common = Counter()
    for doses, bias, noise in product(product((0, 5, 10), repeat=3), (-10, 10), (-1, 0, 1)):
        raw, actual, _, _ = simulate(doses, "leak")
        values = tuple(v + noise + (bias if i in (0, 2) else 0) for i, v in enumerate(raw))
        common.update(cases=1)
        for layout in ("isolated", "shared_feed"):
            sched, ids = setup("paired")
            decision = reconcile_bounded(sched, "paired", Snapshot(ids, 6, values), now=6,
                                         barrier=SettledWindow(ids, 6, True, True), layout=layout)
            wrong = [edge for edge in decision["proven_complete"] if actual[EDGES.index(edge)] != 10]
            if layout == "shared_feed":
                check(not wrong and tuple(actual) in decision["histories"], "Common origin unsafe")
            common.update({layout + "_wrong": len(wrong), layout + "_released": len(decision["proven_complete"])})
            rows.append(dict(mode="common_origin", truth=doses, readings=values, layout=layout,
                             bias=bias, noise=noise, result=decision))
    # Two independent origins can still imitate a completed drain under the shared-feed profile.
    sched, ids = setup("outside")
    outside = reconcile_bounded(sched, "outside", Snapshot(ids, 6, (0, -10, 0, 0, 10)), now=6,
                                barrier=SettledWindow(ids, 6, True, True))
    check("drain" in outside["proven_complete"], "Expected out-of-envelope counterexample")
    if path:
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return dict(by_mode=counts, common_origin=common, isolated_counterexample=bad["proven_complete"],
                two_domain_counterexample=outside["proven_complete"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path)
    print(json.dumps(run(parser.parse_args().traces), indent=2))
