"""A05 synchronous bridge from the A/C/B/D orchestration to C04 message clients.

The runtime remains the single orchestration authority in this integration step.
Each logical role exchanges acknowledged, correlated JSON messages through the
same interface: an in-process local broker for regression or a ZeroMQ ROUTER /
DEALER broker for transport integration. This does not claim four OS processes;
the independent-process topology is covered separately by C04 acceptance.
"""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from l3_system.scheduling.message_bus import (
    AGENT_ROLES,
    LocalMessageClient,
    MessageBusError,
    MessageRouterCore,
    ZmqMessageBroker,
    ZmqMessageClient,
)


class AgentMessageTransport:
    """Lifecycle-managed A/B/C/D message session for one simulation run."""

    def __init__(
        self,
        *,
        backend="local",
        heartbeat_timeout_seconds=30.0,
        delivery_lease_seconds=5.0,
        max_message_ttl_seconds=20.0,
        timeout_ms=2000,
        heartbeat_interval_seconds=5.0,
        event_path=None,
    ):
        if backend not in {"local", "zmq"}:
            raise ValueError("backend must be 'local' or 'zmq'")
        if (heartbeat_timeout_seconds <= 0
                or delivery_lease_seconds <= 0
                or max_message_ttl_seconds <= 0
                or timeout_ms <= 0
                or heartbeat_interval_seconds <= 0
                or heartbeat_interval_seconds >= heartbeat_timeout_seconds):
            raise ValueError("Invalid message transport timeout configuration")

        self.backend = backend
        self.event_path = event_path
        self.trace = []
        self.closed = False
        self.close_errors = []
        self.core = MessageRouterCore(
            roles=AGENT_ROLES,
            heartbeat_timeout_seconds=heartbeat_timeout_seconds,
            delivery_lease_seconds=delivery_lease_seconds,
            max_message_ttl_seconds=max_message_ttl_seconds,
        )
        self.broker = None
        self.clients = {}
        self._zmq_context = None

        try:
            if backend == "local":
                self.clients = {
                    role: LocalMessageClient(self.core, role)
                    for role in sorted(AGENT_ROLES)
                }
            else:
                try:
                    import zmq
                except ImportError as error:
                    raise MessageBusError("pyzmq is required for the ZeroMQ backend") from error
                # All A05 roles run in this process. Shared-context ROUTER/DEALER
                # sockets provide ZeroMQ without opening an OS network listener.
                self._zmq_context = zmq.Context(io_threads=0)
                self.broker = ZmqMessageBroker(
                    core=self.core,
                    timeout_ms=min(timeout_ms, 250),
                    context=self._zmq_context,
                )
                address = self.broker.start()
                for role in sorted(AGENT_ROLES):
                    self.clients[role] = ZmqMessageClient(
                        role, address, timeout_ms=timeout_ms, max_retries=1, context=self._zmq_context,
                    )

            for role in sorted(AGENT_ROLES):
                response = self.clients[role].register()
                if response.get("status") != "registered":
                    raise MessageBusError(
                        f"Could not register role {role}: {response.get('status')}"
                    )
            for client in self.clients.values():
                client.start_heartbeat_pump(heartbeat_interval_seconds)
            self.assert_ready()
        except BaseException:
            self.close()
            raise

    def assert_ready(self):
        if self.closed:
            raise MessageBusError("Agent message transport is closed")
        if self.core.takeover_required:
            raise MessageBusError("Message transport has a pending takeover")
        active = set(self.core.active_roles())
        if active != set(AGENT_ROLES):
            raise MessageBusError(
                "Required roles are not registered: "
                + ", ".join(sorted(set(AGENT_ROLES) - active))
            )
        heartbeat_errors = {
            role: client.heartbeat_error
            for role, client in self.clients.items()
            if client.heartbeat_error
        }
        if heartbeat_errors:
            raise MessageBusError(f"Agent heartbeat failed: {heartbeat_errors}")
        return {"status": "ready", "backend": self.backend, "active_roles": sorted(active)}

    def exchange(
        self,
        sender,
        recipient,
        payload,
        *,
        kind,
        task_id,
        correlation_id,
        subtask_id=None,
        attempt=1,
        episode_id=None,
        state_version=None,
        execution_intent=False,
        ttl_seconds=10.0,
    ):
        """Send, receive, validate and ACK one correlated role message.

        The ACK means the recipient accepted the transport envelope. It is not
        an execution ACK and does not imply that a physical/simulated action ran.
        """
        self.assert_ready()
        if sender not in self.clients or recipient not in self.clients:
            raise ValueError("sender and recipient must be one of A/B/C/D")
        if not isinstance(payload, dict):
            raise ValueError("payload must be a dictionary")
        if (not isinstance(payload.get("schema_version"), str)
                or not payload["schema_version"].strip()
                or not isinstance(payload.get("environment_id"), str)
                or not payload["environment_id"].strip()):
            raise ValueError("A05 messages require schema_version and environment_id")
        message_id = uuid4().hex
        sent = self.clients[sender].send(
            recipient,
            payload,
            kind=kind,
            task_id=task_id,
            subtask_id=subtask_id,
            attempt=attempt,
            episode_id=episode_id,
            state_version=state_version,
            execution_intent=execution_intent,
            correlation_id=correlation_id,
            message_id=message_id,
            ttl_seconds=ttl_seconds,
        )
        if sent.get("status") not in {"accepted", "duplicate"}:
            raise MessageBusError(
                f"{sender}->{recipient} {kind} send rejected: {sent.get('status')}"
            )

        delivery = self.clients[recipient].receive()
        if delivery.get("status") != "message":
            raise MessageBusError(
                f"{recipient} did not receive {kind}: {delivery.get('status')}"
            )
        message = delivery.get("message")
        expected = {
            "message_id": message_id,
            "sender": sender,
            "recipient": recipient,
            "kind": kind,
            "task_id": task_id,
            "subtask_id": subtask_id,
            "attempt": attempt,
            "correlation_id": correlation_id,
            "episode_id": episode_id,
            "state_version": state_version,
            "execution_intent": execution_intent,
            "payload": payload,
        }
        if not isinstance(message, dict) or any(
            message.get(key) != value for key, value in expected.items()
        ):
            raise MessageBusError("Received message identity/correlation mismatch")

        ack = self.clients[recipient].ack(
            message["message_id"], message["delivery_id"]
        )
        if ack.get("status") not in {"acked", "duplicate_ack"}:
            raise MessageBusError(
                f"{recipient} could not acknowledge {kind}: {ack.get('status')}"
            )

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "backend": self.backend,
            "schema_version": payload["schema_version"],
            "environment_id": payload["environment_id"],
            "sender": sender,
            "recipient": recipient,
            "kind": kind,
            "message_id": message_id,
            "correlation_id": correlation_id,
            "task_id": task_id,
            "subtask_id": subtask_id,
            "attempt": attempt,
            "episode_id": episode_id,
            "state_version": state_version,
            "delivery_attempt": message.get("delivery_attempt"),
            "send_status": sent.get("status"),
            "ack_status": ack.get("status"),
            "execution_intent": execution_intent,
        }
        self.trace.append(record)
        if self.event_path is not None:
            from pathlib import Path
            import json

            path = Path(self.event_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        return {"message": message, "send": sent, "ack": ack, "trace": record}

    def close(self):
        if self.closed:
            return
        for role in sorted(self.clients):
            try:
                self.clients[role].close()
            except Exception as error:
                self.close_errors.append(
                    f"{role}: {type(error).__name__}: {error}"
                )
        if self.broker is not None:
            try:
                self.broker.close()
            except Exception as error:
                self.close_errors.append(
                    f"broker: {type(error).__name__}: {error}"
                )
        if self._zmq_context is not None and not self.close_errors:
            self._zmq_context.term()
            self._zmq_context = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
