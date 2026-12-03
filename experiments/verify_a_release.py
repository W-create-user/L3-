"""Run public A01–A10 release checks and retain commands, logs and checksums."""

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from experiments.source_evidence import source_evidence


ROOT = Path(__file__).resolve().parents[1]


def cases(output, profile):
    if profile == "closeout":
        yield "dependencies", ("-m", "pip", "check")
    yield "contracts", ("-m", "unittest", "discover", "-s", "l3_system/tests", "-t", ".")
    yield "docs", ("-m", "experiments.check_docs")
    yield "atropine", ("main.py", "--cycles", "3", "--output", str(output / "atropine"))
    yield "atropine-reject", ("main.py", "--scenario", "reject", "--output", str(output / "atropine-reject"))
    yield "atropine-suite", ("-m", "experiments.run_validation", "--output", str(output / "atropine-suite"))
    yield "console", ("-m", "experiments.verify_a_console", "--output", str(output / "console"))
    if profile == "local":
        return
    yield "c08", ("-m", "unittest", "discover", "-s", "deliverables/C08/tests")
    yield "c10", ("-m", "unittest", "discover", "-s", "deliverables/C10/tests")
    yield "zmq", ("main.py", "--transport", "zmq", "--output", str(output / "zmq"))
    for fault in ("lost-reply", "owner-exit"):
        yield fault, ("-m", "deliverables.C10.live", f"--{fault}", "--out", str(output / fault))
    yield "mab-goal", (
        "main.py", "--environment", "MAbEnvGym", "--seed", "26001", "--max-steps", "10",
        "--goal-timeout", "90", "--goal-spec", "configs/goals/mab_public_buffer_goal.json",
        "--goal-registry", "configs/goals/mab_public_buffer_registry.json",
        "--output", str(output / "mab-goal"),
    )
    yield "mab-receipts", ("-m", "experiments.verify_b_freeze_receipts", "--output", str(output / "mab-receipts"))
    yield "mab-target-revision", ("-m", "experiments.verify_requirements_repair", "--output", str(output / "mab-target-revision"))
    yield "mab-operator-interruption", ("-m", "experiments.verify_operator_interruption", "--output", str(output / "mab-operator-interruption"))

    if profile != "closeout":
        return
    yield "balance-nominal", ("-m", "experiments.verify_balance_recovery")
    yield "mab-balance-observability", ("-m", "experiments.verify_mab_balance_observability", "--output", str(output / "mab-balance-observability"))
    yield "balance-mismatch", ("-m", "experiments.verify_balance_mismatch", "--traces", str(output / "mismatch.jsonl"))
    yield "a07-freeze", ("-m", "experiments.freeze_a07_candidate", "--output", str(output / "a07-freeze"))
    yield "a07-zmq", ("-m", "experiments.verify_a07_integration", "--require-zmq", "--manifest",
                      str(output / "a07-freeze/manifest.json"), "--output", str(output / "a07-zmq"))
    yield "c-public", ("-m", "deliverables.C10.acceptance", "--out", str(output / "c-public"))
    for case, module in (
        ("b03-b04", "verify_b03_b04"),
        ("b04-control-study", "run_b04_control_study"),
        ("mab-joint-gateway", "verify_joint_gateway"),
        ("mab-message-bus-gateway", "verify_message_bus_gateway"),
    ):
        yield case, ("-m", f"experiments.{module}", "--output", str(output / case))
    yield "mab-cnp", ("-m", "experiments.verify_mab_cnp_orchestration", "--output", str(output / "mab-cnp"))
    yield "mab-dispatch", ("-m", "experiments.verify_mab_cnp_failover", "--output", str(output / "mab-dispatch"))
    for case, option, timeout in (
        ("mab-four-process", (), "2000"),
        ("mab-four-process-goal", ("--numeric-goal",), "2000"),
        ("mab-four-process-late", ("--lost-reply",), "1200"),
        ("mab-four-process-owner-exit", ("--owner-exit",), "1200"),
    ):
        yield case, ("-m", "deliverables.C10.live", "--backend", "mab", "--timeout-ms", timeout,
                     *option, "--out", str(output / case))
    yield "d-public-tests", ("-m", "deliverables.D10.verify", "--d-only", "--output", str(output / "d-public-tests"))
    yield "d24-public", ("-m", "deliverables.D07.scripts.run_mab_paired", "--output", str(output / "d24-public"))
    yield "d24-audit", ("-m", "l3_system.monitoring.mab_comparison_audit", "--source-root", str(ROOT),
                        "--root", str(output / "d24-public"), "--output", str(output / "d24-audit.json"))
    yield "a08-public", ("-m", "experiments.verify_a08_public", "--output", str(output / "a08-public"))


def checked_d24_report(output):
    audit_path = output / "d24-audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (audit["planned_runs"] != 90 or audit["successful_runs"] != 90
            or audit["verified_initial_state_pairs"] != 30
            or audit["unverified_native_step_calls"] != 0):
        raise ValueError("D24 public regression failed the expected 90/90 verified matched runs")


def run(output, profile):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONUTF8": "1"}
    sources = source_evidence(ROOT)
    results = []
    for name, args in cases(output, profile):
        log = output / f"{name}.log"
        started = time.monotonic()
        with log.open("wb") as stream:
            try:
                result = subprocess.run(
                    [sys.executable, *args], cwd=ROOT, env=environment,
                    stdout=stream, stderr=subprocess.STDOUT, timeout=180, check=False,
                )
                exit_code = result.returncode
                if name == "d24-audit" and exit_code == 0:
                    try:
                        checked_d24_report(output)
                    except (OSError, ValueError, KeyError) as error:
                        exit_code = 1
                        stream.write(f"\n{error}\n".encode())
            except subprocess.TimeoutExpired:
                exit_code = 124
                stream.write(b"\nRelease check reached its 180-second limit.\n")
        entry = {"case": name, "args": list(args), "exit_code": exit_code,
                 "wall_seconds": round(time.monotonic() - started, 3), "log": log.name}
        results.append(entry)
        print(f"{name}: {'PASS' if exit_code == 0 else 'FAIL'} ({entry['wall_seconds']} s)", flush=True)
    success = all(entry["exit_code"] == 0 for entry in results)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dependencies = sorted({(d.metadata["Name"], d.version) for d in metadata.distributions()})
    (output / "report.json").write_text(
        json.dumps({"commit": commit, "source_evidence": sources,
                    "python": sys.version.split()[0], "installed_packages": dict(dependencies), "profile": profile,
                    "public_simulation_only": True, "blind_holdout_executed": False,
                    "passed": success, "cases": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    checksums = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(output).as_posix()}"
                 for path in sorted(output.rglob("*")) if path.is_file()]
    (output / "SHA256SUMS").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", choices=("local", "full", "closeout"), default="full")
    args = parser.parse_args()
    if not run(args.output, args.profile):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
