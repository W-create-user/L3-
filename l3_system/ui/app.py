"""Loopback Flask console for a single local A simulation session."""
import argparse
import json
import math
import os
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from threading import Lock, Thread
from datetime import datetime, timezone
from uuid import uuid4

from flask import Flask, abort, jsonify, redirect, render_template, request, url_for

from l3_system.main import _plain
from l3_system.planning.goal_runtime import open_environment
from .operator_session import OperatorSession


def create_app(system, *, environment, goal=None, registry=None, separate_confirmation=False,
               controller='reference', background=False, background_submit=None, llm_parser=None):
    """The CLI opts into two-step recovery; existing D HTTP harnesses retain their contract."""
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 65536
    app.config["TRUSTED_HOSTS"] = ["localhost", "127.0.0.1"]
    session = OperatorSession(system, environment, goal, registry, separate_confirmation=separate_confirmation,
                              controller=controller, llm_parser=llm_parser)
    if background and getattr(session.adapter, 'requires_main_thread', False) and background_submit is None:
        raise ValueError('This native solver requires a main-thread background dispatcher')
    lock = Lock()
    revision = 0
    token = token_urlsafe(32)
    job = {'running': False, 'pause': None, 'error': None, 'thread': None, 'plan_id': None}
    planning_feedback = None
    planning_pending = False
    app.extensions['l3_background'] = job

    def stop_requested():
        with lock:
            return job['pause'] is not None

    def run_background():
        # Only this worker accesses the simulator while running. HTTP handlers
        # use the command mailbox, never reset or read a busy native solver.
        result = None
        history_start = len(system.history)
        try:
            result = session.cycle(stop_requested=stop_requested, plan_id=job["plan_id"])
        except BaseException as exc:
            with lock:
                job['error'] = type(exc).__name__
                system._transition('takeover_requested', 'console_worker_failed',
                                   error_type=type(exc).__name__)
            if not isinstance(exc, Exception):
                raise
        finally:
            with lock:
                try:
                    if job['pause'] is not None:
                        command = job['pause']
                        if system.state == 'autonomous':
                            session.pause(command['operator'], command['reason'])
                        session.record('operator_pause_applied', command['operator'], command['reason'],
                                       requested_at=command['requested_at'],
                                       applied_step_count=session.adapter.step_count)
                        session.acknowledged = None
                    if system.event_path is not None:
                        directory = system.event_path.parent / 'console_runs'
                        directory.mkdir(parents=True, exist_ok=True)
                        target = directory / (job['run_id'] + '.json')
                        temporary = target.with_suffix('.tmp')
                        with temporary.open('w', encoding='utf-8') as stream:
                            json.dump(_plain({'run_id': job['run_id'], 'result': result,
                                'cycles': system.history[history_start:], 'pause': job['pause'],
                                'error': job['error'], 'system_state': system.state}),
                                stream, ensure_ascii=False, allow_nan=False)
                            stream.flush()
                            os.fsync(stream.fileno())
                        temporary.replace(target)
                except Exception as exc:
                    job['error'] = type(exc).__name__
                    system._transition('takeover_requested', 'console_audit_failed',
                                       error_type=type(exc).__name__)
                    raise
                finally:
                    job['running'] = False

    @app.get("/")
    def dashboard():
        with lock:
            if job['running']:
                return render_template('running.html', token=token, revision=revision,
                                       pause_pending=job['pause'] is not None)
            latest = system.history[-1] if system.history else {}
            latest_summary = latest.get("summary", {})
            parent_plan = latest.get("parent_task", {})
            assignment_history = latest.get("assignments", [])
            transport_trace = latest_summary.get("transport_trace", [])
            transport_backend = getattr(getattr(system, "message_transport", None), "backend", None)
            try:
                observation = _plain(system.executor.get_observation())
            except RuntimeError:
                observation = None
            review = next((review for item in reversed(system.history)
                           for stage in reversed(item["stage_results"])
                           for review in (stage.get("state_review"),
                                          stage.get("execution_result", {}).get("safety_decision"),
                                          stage.get("safety_decision"))
                           if review is not None), None)
            points = []
            for item in system.history[max(session.episode_history_start, len(system.history) - 30):]:
                for stage in item["stage_results"]:
                    result = stage.get("execution_result", {})
                    values = result.get("observation")
                    if result.get("success") is True and values:
                        index = 6 if environment == "AtropineEnvGym" else 17
                        if len(values) > index and math.isfinite(values[index]):
                            points.append((result["step_count"], values[index]))
            return render_template(
                "dashboard.html", environment=environment, state=system.state,
                step=system.executor.adapter.step_count, latest=latest.get("summary", {}),
                observation=observation, transitions=system.transitions[-10:],
                stages=latest.get("stage_results", []),
                active_workers=sorted(system.scheduler.active_agent_tasks),
                token=token, revision=revision, review=review,
                points=points, updated_at=session.updated_at, goal=session.goal,
                acknowledged=session.acknowledged == session.confirmation_key(),
                separate_confirmation=separate_confirmation,
                controller=session.controller,
                parent_plan=parent_plan,
                assignment_history=assignment_history,
                transport_backend=transport_backend,
                transport_trace=transport_trace[-12:],
                transport_message_count=latest_summary.get("transport_message_count", 0),
                r03_enabled=bool(getattr(getattr(system.monitor, 'process_rules', None), 'enabled', False)),
                numeric_result=session.last_goal_result["summary"] if session.last_goal_result else None,
                worker_error=job['error'], llm_enabled=llm_parser is not None,
                llm_control_configured=environment != 'MAbEnvGym' or session.goal is not None,
                proposal=session.proposal if session.proposal and session.proposal['binding'] == session.confirmation_key() else None,
                planning_feedback=planning_feedback, planning_pending=planning_pending,
            )

    def read_jsonl_tail(path, limit=12):
        if path is None:
            return []
        try:
            with Path(path).open("rb") as stream:
                size = stream.seek(0, os.SEEK_END)
                start = max(0, size - 65536)
                stream.seek(start)
                tail = stream.read(size - start)
            if start:
                tail = tail.partition(b"\n")[2]
            lines = tail.split(b"\n")
        except (OSError, TypeError, ValueError):
            return []
        records = []
        for line in lines[-limit - 1:]:
            try:
                records.append(json.loads(line))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
        return records[-limit:]

    @app.get("/status")
    def status():
        with lock:
            latest = system.history[-1] if system.history else {}
            transport = getattr(system, "message_transport", None)
            core = getattr(transport, "core", None)
            transport_snapshot = core.snapshot() if core is not None else {}
            message_path = getattr(transport, "event_path", None)
            active = bool(job["running"])
            active_task_id = job["plan_id"] if active else None
            last_task_id = job.get("previous_task_id") if active else latest.get("summary", {}).get("task_id")
            return jsonify({
                "running": active,
                "planning_pending": planning_pending,
                "pause_pending": active and job["pause"] is not None,
                "system_state": system.state,
                "step_count": None if active else system.executor.adapter.step_count,
                "latest_task_id": active_task_id if active else last_task_id,
                "active_task_id": active_task_id,
                "active_run_id": job.get("run_id") if active else None,
                "last_completed_task_id": last_task_id,
                "transport_backend": getattr(transport, "backend", None),
                "transport": transport_snapshot,
                "events": read_jsonl_tail(system.event_path, 12),
                "messages": read_jsonl_tail(message_path, 12),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })

    def consume_revision():
        nonlocal revision
        if request.form.get("revision") != str(revision):
            abort(409, "This form has already been used or is out of date.")
        revision += 1

    def plan_task():
        nonlocal planning_feedback, planning_pending
        with lock:
            if job['running'] or planning_pending:
                abort(409, "A simulation or task preview is already in progress.")
            consume_revision()
            planning_feedback = None
            try:
                planning = session.begin_plan(request.form.get('task_scope', 'inspect_state'))
            except ValueError as exc:
                planning_feedback = str(exc)
                return redirect(url_for("dashboard"), code=303)
            except RuntimeError as exc:
                abort(409, str(exc))
            planning_pending = True

        result = None
        try:
            result = session.resolve_plan(request.form.get('task_description', ''), planning)
        except RuntimeError as exc:
            abort(409, str(exc))
        finally:
            with lock:
                planning_pending = False
                if result is not None:
                    planning_feedback = session.finish_plan(planning, *result)
        return redirect(url_for("dashboard"), code=303)

    @app.post("/<operation>")
    def operate(operation):
        if operation not in {"cycle", "pause", "confirm", "revise", "resume", "plan"}:
            abort(404)
        if not compare_digest(request.form.get("token", "").encode(), token.encode()):
            abort(403)
        if operation == "plan":
            return plan_task()
        with lock:
            consume_revision()
            operator, reason = request.form.get("operator"), request.form.get("reason")
            plan_id = request.form.get("plan_id")
            try:
                if operation == 'cycle' and llm_parser is not None and not job['running']:
                    session.require_current_plan(plan_id=plan_id)
                if job['running']:
                    if operation != 'pause':
                        raise RuntimeError('A simulation is running; request pause and wait for its receipt')
                    session.require_operator(operator, reason)
                    if job['pause'] is not None:
                        raise RuntimeError('A pause request is already pending')
                    command = {'operator': operator, 'reason': reason,
                               'requested_at': datetime.now(timezone.utc).isoformat()}
                    job['pause'] = command
                    if system.event_path is not None:
                        journal = system.event_path.with_name('operator_commands.jsonl')
                        try:
                            journal.parent.mkdir(parents=True, exist_ok=True)
                            with journal.open('a', encoding='utf-8') as stream:
                                stream.write(json.dumps({'event': 'pause_requested', **command},
                                                        ensure_ascii=False) + '\n')
                                stream.flush()
                                os.fsync(stream.fileno())
                        except OSError as exc:
                            command['journal_error'] = type(exc).__name__
                            job['error'] = type(exc).__name__
                            abort(503, 'Pause requested. Audit storage failed.')
                elif operation == 'cycle' and background:
                    if system.state != 'autonomous':
                        raise RuntimeError('Human confirmation is required before another cycle')
                    previous_task_id = system.history[-1]['summary']['task_id'] if system.history else None
                    job.update(running=True, pause=None, error=None, run_id=str(uuid4()),
                               plan_id=plan_id, previous_task_id=previous_task_id)
                    try:
                        if background_submit is not None:
                            job['thread'] = background_submit(run_background)
                        else:
                            thread = Thread(target=run_background, name='l3-simulation', daemon=False)
                            job['thread'] = thread
                            thread.start()
                    except Exception:
                        job['running'] = False
                        raise
                elif operation == "cycle":
                    session.cycle(plan_id=plan_id)
                elif operation == "pause":
                    session.pause(operator, reason)
                elif operation == "confirm":
                    session.confirm(operator, reason)
                elif operation == "revise":
                    session.revise_goal(operator, reason, lower=request.form.get("lower", ""),
                                        upper=request.form.get("upper", ""))
                else:
                    session.resume(operator, reason, reset=request.form.get("reset") == "yes")
            except ValueError:
                abort(400, "Invalid operator, reason or target range.")
            except RuntimeError as exc:
                abort(409, str(exc))
        return redirect(url_for("dashboard"), code=303)

    @app.after_request
    def prevent_stale_forms(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    return app


def main():
    parser = argparse.ArgumentParser(description="Local L3 simulation console")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--port", default=5000, type=int)
    parser.add_argument("--seed", default=1101, type=int)
    parser.add_argument("--environment", choices=("AtropineEnvGym", "MAbEnvGym"), default="AtropineEnvGym")
    parser.add_argument("--transport", choices=("local", "zmq"), default="local",
                        help="A/B/C/D lifecycle message backend")
    parser.add_argument("--goal-spec", type=Path)
    parser.add_argument("--goal-registry", type=Path)
    parser.add_argument("--controller", choices=("reference", "buffer-p"), default="reference")
    parser.add_argument("--process-rules", type=Path)
    parser.add_argument("--allow-experimental-rules", action="store_true")
    parser.add_argument("--llm-intent", action="store_true")
    args = parser.parse_args()
    llm_parser = None
    if args.llm_intent:
        from l3_system.planning.llm_goal_parser import LLMGoalParser
        llm_parser = LLMGoalParser()
    if (args.goal_spec is None) != (args.goal_registry is None):
        parser.error("--goal-spec and --goal-registry must be supplied together")
    goal = json.loads(args.goal_spec.read_text(encoding="utf-8")) if args.goal_spec else None
    registry = json.loads(args.goal_registry.read_text(encoding="utf-8")) if args.goal_registry else None
    from l3_system.integration import build_monitor
    from l3_system.execution import ExecutionAgent
    from l3_system.runtime import MultiAgentSystem
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with open_environment(args.environment) as adapter:
        monitor = build_monitor(adapter, rules_path=args.process_rules,
                                allow_experimental=args.allow_experimental_rules)
        executor = ExecutionAgent(adapter, log_path=args.output_dir / "B_events.jsonl")
        executor.reset(seed=args.seed)
        from l3_system.scheduling.agent_transport import AgentMessageTransport
        message_transport = AgentMessageTransport(
            backend=args.transport,
            event_path=args.output_dir / "agent_messages.jsonl",
        )
        system = MultiAgentSystem(
            executor=executor, monitor=monitor,
            event_path=args.output_dir / "events.jsonl",
            message_transport=message_transport,
        )
        from werkzeug.serving import make_server
        from .dispatch import MainThreadDispatcher
        dispatcher = MainThreadDispatcher()
        app = create_app(system, environment=args.environment, goal=goal, registry=registry,
                         separate_confirmation=True, controller=args.controller, background=True,
                         background_submit=dispatcher.submit, llm_parser=llm_parser)
        server = make_server('127.0.0.1', args.port, app, threaded=True)
        http_thread = Thread(target=server.serve_forever, name='l3-http', daemon=True)
        http_thread.start()
        print(f'L3 simulation console: http://127.0.0.1:{server.server_port}/', flush=True)
        try:
            while http_thread.is_alive():
                dispatcher.run_once()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
            http_thread.join()
            # Pending commands have not yet dispatched; do not execute them on exit.
            if app.extensions['l3_background']['running']:
                system._transition('takeover_requested', 'console_shutdown')
            message_transport.close()


if __name__ == "__main__":
    main()
