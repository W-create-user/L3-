# A06 Flask console and operator handover

Date: 2026-12-01

## Implemented scope

The Flask console now uses the same MultiAgentSystem runtime and can attach the A05 message transport. The console remains a local simulation operator interface; it is not an industrial control-room HMI and does not provide plant-grade authentication or a physical emergency stop.

## Operator workflow

- Read-only dashboard: selected environment, runtime state, simulation step, GoalSpec, recent observation trend, most recent D review, HTN subtasks, CNP assignment history, A/B/C/D message route records, and update timestamp.
- Operator actions: request pause, confirm takeover, revise a configured numeric target, and confirm resume. Each write action requires an operator and reason.
- Request protection: per-page token plus monotonic form revision prevents stale/replayed forms from applying the same command twice.
- Resume protection: the server-side OperatorSession and MultiAgentSystem validate current observation, outstanding C locks, pending B requests, prior execution uncertainty, and explicit confirmation. The browser never writes the runtime state directly.
- Background status: while a simulation is active, the page polls a read-only /status endpoint. The endpoint reads event/message journals and runtime metadata; it does not query the native solver's live state while that solver is busy.
- Native solver threading: the existing MainThreadDispatcher continues to keep solver work on the main thread while Flask handles HTTP requests on a separate thread.

## Transport selection

The console CLI accepts --transport local or --transport zmq. Both use the A05 AgentMessageTransport adapter. ZeroMQ here means the ROUTER/DEALER message transport is enabled; the full console remains one Python process with logical A/B/C/D handlers. Independent role processes are a separate C04 test topology.

Example:

```powershell
python -m l3_system.ui.app --output-dir outputs/console-local --transport local
python -m pip install -r requirements-a-release.txt
python -m l3_system.ui.app --output-dir outputs/console-zmq --transport zmq
```

The CLI binds the Flask server to 127.0.0.1 by default. The console writes events.jsonl, agent_messages.jsonl, B_events.jsonl, operator_commands.jsonl when used, and per-run console snapshots under the event directory.

## Safety boundary

Pause prevents subsequent control steps at the next checked execution boundary; it cannot interrupt a solver call already in progress and is not a physical emergency stop. Resume is a server-side transition after operator confirmation and backend checks. Screenshots or a successful HTTP response are not substitutes for the underlying takeover/recovery tests.
