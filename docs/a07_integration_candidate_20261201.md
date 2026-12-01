# A07 integration candidate freeze and fault matrix

Date: 2026-12-01

## Candidate definition

Candidate ID: L3-A07-20261201.

The candidate is a research integration snapshot, not a production release or industrial safety certification. Its configuration is stored in configs/research/a07_integration_candidate_20261201.json. The freeze utility refuses to create a manifest when tracked or untracked working-tree changes are present. It records the source commit, Python/platform/dependency versions, per-file SHA-256 hashes, an aggregate source hash, and a manifest hash.

## Reproducible fault matrix

The A07 verification runner aggregates the existing regression classes and the new request/state/step cross-checks:

- Normal control cycle: one successful environment step, one request ID from preparation through execution, state_version changes from the prepared version to the returned version, and all C locks are released.
- Dependency blocked: no dispatch or environment step.
- D preflight rejection: the decision is routed to B and the environment step count remains zero.
- Late/stale message: an old bid response cannot be reused for a later subtask.
- Worker disconnect: a prepared request is cancelled, no step occurs, and locks are not silently retained.
- Environment exception: execution fails closed and does not repeat an uncertain step.
- Unknown execution result: the runtime does not retry the action automatically.
- Takeover and recovery: pause, operator confirmation, stale observation/lock checks and resume are exercised without treating a web response as proof of solver interruption.
- A05 transport: local and ZeroMQ message lifecycle paths are exercised.
- A06 console: status endpoint, operator cycle, audit records and stale-form replay rejection are exercised.

The verification runner emits a machine-readable report with per-test status and required-scenario coverage. The freeze manifest and report are stored as CI artifacts under outputs/a07-candidate and outputs/a07-integration.

## Reproduction

```powershell
# Run from a clean repository checkout with release dependencies installed
python -m pip install -r requirements-a-release.txt
python -m experiments.freeze_a07_candidate --output outputs/a07-candidate
python -m experiments.verify_a07_integration --output outputs/a07-integration --manifest outputs/a07-candidate/manifest.json --require-zmq
```

The CI job runs the freeze before generating other output directories so the clean-tree requirement is meaningful.

## Evidence limits

Most A07 fault-path tests use FakeAdapter to inject deterministic failures. Those tests validate software contracts and must not be described as SMPL process runs. The same CI workflow separately runs the C04 four-process ZeroMQ transport and gateway checks, the B04 mAb control study, the C deliverable acceptance, and D04 fusion tests. Their scopes remain separate; a passing aggregate workflow does not establish a single four-process real-SMPL production run.

The candidate's default Atropine R-03 activation remains false. Atropine and mAb rules, coordinate systems, and thresholds are not interchangeable. No performance target is declared achieved by this fault matrix.
