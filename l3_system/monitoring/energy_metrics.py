"""Integrate trace-aligned interval-average power supplied by an evidence source."""
import math
import re


SCHEMA_VERSION = "D24IntervalPower/1.1"


def _finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def audit_paired_energy(record, runs, *, plan_sha256, run_report_sha256, sampling_period_min):
    """Require one measured or modeled mean-kW value per recorded native step.

    Source metadata documents the claimed calibration or model basis. The
    caller remains responsible for validating the provenance it supplies.
    """
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Expected {SCHEMA_VERSION} data bound to the recorded native traces")
    if record.get("plan_sha256") != plan_sha256 or record.get("power_unit") != "kW":
        raise ValueError("Power data must reference this frozen plan and use kW")
    if record.get("run_report_sha256") != run_report_sha256:
        raise ValueError("Power data must reference this exact native run report")
    source = record.get("source")
    if (not isinstance(source, dict)
            or source.get("kind") not in ("calibrated_meter", "validated_simulation_model")
            or not isinstance(source.get("reference"), str) or not source["reference"].strip()
            or not isinstance(source.get("scope"), str) or not source["scope"].strip()
            or not isinstance(source.get("sha256"), str) or not re.fullmatch("[a-f0-9]{64}", source["sha256"])):
        raise ValueError("Power data requires source kind, reference, measurement scope and source SHA-256")
    if not _finite_number(sampling_period_min) or sampling_period_min <= 0:
        raise ValueError("Sampling period must be positive and expressed in minutes")

    trace_hashes = record.get("trace_sha256_by_run")
    expected_hashes = {run["run_id"]: run.get("trace_sha256") for run in runs if run["step_calls"]}
    if (any(not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value)
            for value in expected_hashes.values()) or trace_hashes != expected_hashes):
        raise ValueError("Power data must match the recorded native trace SHA-256 for every run with steps")
    if any(run.get("unverified_step_calls", 0)
           or run.get("complete_power_intervals", run["step_calls"]) != run["step_calls"] for run in runs):
        raise ValueError("Power integration requires each native interval to be verified complete")

    intervals = record.get("intervals")
    if not isinstance(intervals, list):
        raise ValueError("Power intervals must be an array")
    required = {(run["run_id"], step) for run in runs for step in range(1, run["step_calls"] + 1)}
    power = {}
    for interval in intervals:
        if (not isinstance(interval, dict) or not isinstance(interval.get("run_id"), str)
                or type(interval.get("step")) is not int):
            raise ValueError("Each power interval must identify a run and integer native step")
        key = interval["run_id"], interval["step"]
        value = interval.get("mean_kw")
        if key not in required or key in power or not _finite_number(value) or value < 0:
            raise ValueError("Power interval is duplicated, outside the native trace or invalid")
        power[key] = value
    if required != power.keys():
        raise ValueError("Power evidence is incomplete for recorded native steps")

    by_run = {}
    pairs = {}
    for run in runs:
        run_id = run["run_id"]
        try:
            total = math.fsum(power[(run_id, step)] * (sampling_period_min / 60)
                              for step in range(1, run["step_calls"] + 1))
        except OverflowError as error:
            raise ValueError("Integrated energy exceeds numeric range") from error
        if not math.isfinite(total):
            raise ValueError("Integrated energy must be finite")
        by_run[run_id] = total if run["step_calls"] else None
        if run["success"] and run["step_calls"]:
            pairs.setdefault(run["pair_id"], {})[run["arm"]] = total
    paired = {}
    for baseline in ("traditional_controller", "single_agent"):
        complete = [pair for pair in pairs.values() if {baseline, "four_agent"} <= pair.keys()]
        count = len(complete)
        mean_base = math.fsum(pair[baseline] / count for pair in complete) if count else None
        mean_four = math.fsum(pair["four_agent"] / count for pair in complete) if count else None
        relative = 1 - mean_four / mean_base if mean_base else None
        if relative is not None and not math.isfinite(relative):
            raise ValueError("Relative energy reduction exceeds numeric range")
        paired[baseline] = {
            "paired_successes": count,
            "mean_baseline_kwh": mean_base,
            "mean_four_agent_kwh": mean_four,
            "relative_reduction": relative,
        }
    return {"unit": "kWh", "source": dict(source), "covered_intervals": len(power),
            "by_run_kwh": by_run, "trace_sha256_by_run": expected_hashes,
            "successful_pairs_vs_baselines": paired}
