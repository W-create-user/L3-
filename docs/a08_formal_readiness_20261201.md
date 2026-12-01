# A08 formal mAb experiment readiness — 2026-12-01

## Current decision

A08-MAB-03 is not ready for a formal blind holdout run. The repository's joint candidate and decision files explicitly set formal_launch_authorized=false and await A/B/C/D sign-off. The readiness checker is a non-launching audit; it does not read the private D07 seed list and does not execute B08 or D07 experiment runners.

## Checks performed

The A-owned readiness checker verifies:

- Frozen A/C, B and D source file hashes against the current repository.
- Availability of the recorded source commits.
- Consistency of the holdout commitment hash between the candidate and joint request, without opening the private seed list.
- A/B/C/D sign-off fields and formal launch flags.
- Holdout account-isolation and execution status.
- Effective primary gate configuration hash and formal runner/dependency-lock identity.
- D07 runner seed source and B08 development-only scope.
- The evidence boundary of C08's logical-resource benchmark.

It emits outputs/a08-readiness/readiness.json and readiness.sha256 in CI. A blocked result is expected until the missing prerequisites are resolved.

## Known blockers from the committed project records

- Joint sign-offs are not present; A08 candidate status is awaiting_joint_signoff.
- Formal launch is explicitly unauthorized in the A08 candidate and acceptance decision.
- The D07 holdout access-isolation check is false; the new holdout is not executed.
- Formal runner commit, runner SHA-256, dependency-lock SHA-256 and public-fixture end-to-end validation fields are null.
- The effective primary D gate configuration hash is null.
- The D07 paired runner still enumerates the previously disclosed 26001–26030 development seeds; it is not a runner for the committed new holdout.
- The B08 runner is labelled development-only; D closeout explicitly leaves full training unauthorized.
- A05/A06 changed A/C main.py and runtime.py after the November joint freeze. Their old hashes must be re-frozen and re-reviewed before A08 can be signed.
- C08's 90-run/1,260-task results describe a logical resource fixture. They are not evidence of mAb plant throughput, physical resource capacity, or the A08 20% efficiency target.

## Required sequence before any formal launch

1. Re-freeze the A/C, B and D source commits, effective controller/gate configuration, dependency lock, and formal runner identity.
2. Have A/B/C/D review and sign the exact same freeze manifest and acceptance/statistical plan.
3. Verify D custodian/runner account isolation and holdout access controls without disclosing the seed list to policy authors.
4. Confirm the trusted startup certificate, 10-step/90-second budget accounting, model-domain gate and whether any learned gate is in scope.
5. Run the public fixture end-to-end and verify that the runner cannot access evaluator truth, fault labels, schedules or holdout seeds.
6. Only after explicit formal_launch_authorized=true and a frozen new holdout may D execute the preregistered paired experiment.

No blind holdout or full B08 training was launched during this audit. Do not infer a pass rate, 20% efficiency improvement, physical safety certification, or formal research acceptance from the current development and logical-resource evidence.
