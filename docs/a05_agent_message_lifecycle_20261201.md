# A05 A/B/C/D message lifecycle integration

Date: 2026-12-01

## Scope

This increment connects the existing run_control_cycle orchestration to the C04 message-bus contract. It does not replace the HTN planner, CNP scheduler, B execution gateway, or D safety rules. The message transport is a correlated control-plane path around those existing modules.

## Runtime sequence

For each ready HTN subtask, the integration routes:

1. A -> C / task_announcement: the task, parent task identity, and goal are announced to the scheduler.
2. C -> A / assignment_awarded: C returns the selected CNP award and ranked-bid evidence.
3. C -> assigned role / task_dispatch: the awarded logical role receives its task identity and assignment.
4. B -> D / action_candidate: B's prepared ActionRequest and its source observation are routed to D.
5. D -> B / safety_decision: D's preflight decision and the fresh pre-dispatch decision are routed back to B.
6. B -> C / execution_feedback: after the B gateway returns, the request identity, execution status, state version, and step count are routed to C.
7. role -> C / stage_result and C -> A / subtask_feedback: stage results and terminal scheduler feedback are returned to A. A's next task announcement is the next planning/evaluation iteration.

Each envelope carries schema_version, environment_id, task_id, subtask_id, attempt, episode_id, state_version, and correlation_id. agent_messages.jsonl records the accepted and acknowledged message metadata. The normal event log also records agent_message_routed events.

## Backends

- local: uses the C04 LocalMessageClient against an in-process MessageRouterCore. This preserves a deterministic local regression backend.
- zmq: uses four role-specific ZmqMessageClient DEALER connections to a ROUTER broker. In this A05 CLI integration the broker and logical role handlers are hosted by the same Python process. It is a ZeroMQ transport run, not a claim that the full SMPL execution has moved to four independent OS processes.
- C04 separately tested four independent role processes and broker restart/failure semantics. Its archived cross-process gateway probe used a test adapter; the local mAb gateway probe is a separate one-step test. Do not merge those scopes into a claim of four-process real-SMPL execution.

The message ACK confirms transport-envelope receipt only. It is not proof that an environment step executed. The B ExecutionAgent remains the sole owner of env.step; D's pre-dispatch review remains mandatory. The A05 transport messages use execution_intent=false because this bridge ACKs role-envelope receipt synchronously. C04's separate execution-intent/quarantine protocol remains the evidence for uncertain in-flight execution and human reconciliation.

## Reproduction

From the repository root, with the environment dependencies installed:

```powershell
# Local message-bus backend
python main.py --transport local --environment AtropineEnvGym --scenario normal --cycles 1 --output-dir outputs/a05-local

# ZeroMQ backend (requires requirements-a-release.txt / pyzmq)
python -m pip install -r requirements-a-release.txt
python main.py --transport zmq --environment AtropineEnvGym --scenario normal --cycles 1 --output-dir outputs/a05-zmq

# Run focused contract tests
python -m unittest l3_system.tests.test_a05_agent_message_lifecycle -v
```

Expected normal-path invariant: one approved environment step, all C locks released, every routed envelope acknowledged, and a common correlation ID across the run. The focused test also checks that an unavailable B dispatch fails closed before any step and that a D rejection is routed to B without advancing the environment.

## Evidence boundaries

- A05TestFixtureEnv is a test fixture, not SMPL.
- environment_id in live runs comes from the selected adapter metadata; a missing environment identity is not silently relabelled as mAb.
- Logical worker registration and bids are not physical equipment telemetry.
- This increment does not establish persistent broker storage, durable execution receipts, exactly-once delivery, or independent process execution for the full SMPL main workflow.
- C05/C06 MADDPG learning, C08 scheduling performance experiments, A06 web operations, D05 confidence calibration, and formal production acceptance remain separate tasks.
