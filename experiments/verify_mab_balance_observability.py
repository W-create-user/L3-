"""Native mAb volume-balance observability test. No resource-release authority."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from l3_system.agents.monitoring_agent import MonitoringAgent
from l3_system.execution import ExecutionAgent, MAbAdapter


def run(directory):
    directory.mkdir(parents=True, exist_ok=False)
    area = math.pi * (5 / 2) ** 2  # native upstream buffer diameter, dm
    tol_l = 0.001  # numerical comparison tolerance in the fixture, litres
    rows = []
    with MAbAdapter(max_steps=2) as adapter:
        executor = ExecutionAgent(adapter, log_path=directory / "B_events.jsonl")
        monitor = MonitoringAgent(adapter.action_space, adapter.observation_space)
        for label, inlet, outlet in (("steady", 0, 0), ("equal_increase", .02, .02),
                                      ("inlet_only", .02, 0)):
            executor.reset(seed=1610)
            initial = np.asarray(adapter.get_safety_observation())
            if rows and not np.array_equal(initial, initial_ref):
                raise ValueError("Native comparisons require identical initial states")
            initial_ref = initial
            coordinate = adapter.action_coordinates
            physical = np.asarray(coordinate.to_physical(adapter._env.steady_actions)).copy()
            physical[3] += inlet
            physical[7] += outlet
            action = coordinate.from_physical(physical)
            request = executor.prepare_action(dict(task_id=label, task_type="control_cycle"), action=action)
            review = monitor.check_request(request, request["observation"])
            result = executor.execute_action(request, review)
            if review["decision"] != "pass" or not result["success"]:
                raise RuntimeError("Native action not completed")
            actual = coordinate.to_physical(result["action"])
            raw_height = adapter.get_safety_observation()[17]
            delta = area * adapter._xscale[17] * (raw_height - initial[17])
            period = adapter.metadata["sampling_period"]["value"]
            inflow, outflow = actual[3] * period, actual[7] * period
            if not abs(delta - (inflow - outflow)) <= tol_l:
                raise ValueError("Native model violates fixture balance tolerance")
            rows.append(dict(case=label, integrated_inlet_l=float(inflow), integrated_outlet_l=float(outflow),
                             buffer_volume_change_l=float(delta), sampling_period_min=period))
    base, equal, single = rows
    if (abs(base["buffer_volume_change_l"] - equal["buffer_volume_change_l"]) > tol_l
            or equal["integrated_inlet_l"] - base["integrated_inlet_l"] < 1
            or single["buffer_volume_change_l"] - base["buffer_volume_change_l"] < 1):
        raise ValueError("Expected ambiguous pair and distinguishable positive control")
    report = dict(native_steps=len(rows), tolerance_l=tol_l, rows=rows,
                  independent_flow_meters=False, unlocks_issued=0)
    (directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output), indent=2))
