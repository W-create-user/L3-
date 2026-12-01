"""At-least-once A/B/C/D message routing over local or ZeroMQ transports.

The broker deduplicates request IDs and message IDs, correlates acknowledgements,
enforces role identity/heartbeats and redelivers unacknowledged messages after a
process/session change. This is not an exactly-once execution guarantee: B's
execution gateway and state reconciliation remain authoritative.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from collections import OrderedDict, deque
from uuid import uuid4

from l3_system.scheduling.transport import (
    MAX_FRAME,
    TransportError,
    TransportTimeout,
    ZmqDealerEndpoint,
    ZmqRouterEndpoint,
)

AGENT_ROLES = frozenset({"A", "B", "C", "D"})


class MessageBusError(RuntimeError):
    pass


def _canonical_bytes(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _nonempty(value, field, limit=128):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{field} must be a nonempty string of at most {limit} characters")
    return value.strip()


class MessageRouterCore:
    """Single-thread-safe routing state shared by local and ZeroMQ clients."""

    def __init__(
        self,
        *,
        roles=AGENT_ROLES,
        heartbeat_timeout_seconds=2.0,
        delivery_lease_seconds=0.5,
        max_message_ttl_seconds=30.0,
        max_pending_per_role=1000,
        max_frame=MAX_FRAME,
        max_dedupe_entries=10000,
        clock=time.monotonic,
        wall_clock=time.time,
    ):
        self.roles = frozenset(roles)
        if not self.roles or any(not isinstance(role, str) or not role for role in self.roles):
            raise ValueError("roles must contain nonempty strings")
        for name, value in (
            ("heartbeat_timeout_seconds", heartbeat_timeout_seconds),
            ("delivery_lease_seconds", delivery_lease_seconds),
            ("max_message_ttl_seconds", max_message_ttl_seconds),
        ):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if type(max_pending_per_role) is not int or max_pending_per_role < 1:
            raise ValueError("max_pending_per_role must be a positive integer")
        if type(max_frame) is not int or not 0 < max_frame <= 1_048_576:
            raise ValueError("max_frame must be between 1 and 1048576")
        if type(max_dedupe_entries) is not int or max_dedupe_entries < 100:
            raise ValueError("max_dedupe_entries must be at least 100")
        self.heartbeat_timeout_seconds = float(heartbeat_timeout_seconds)
        self.delivery_lease_seconds = float(delivery_lease_seconds)
        self.max_message_ttl_seconds = float(max_message_ttl_seconds)
        self.max_pending_per_role = max_pending_per_role
        self.max_frame = max_frame
        self.max_dedupe_entries = max_dedupe_entries
        self.clock = clock
        self.wall_clock = wall_clock
        self.sessions = {}
        self.queues = {role: deque() for role in self.roles}
        self.messages = {}
        self.message_order = deque()
        self.request_cache = OrderedDict()
        self.message_fingerprints = {}
        self.role_loss_events = deque(maxlen=max_dedupe_entries)
        self.takeover_event_history = deque(maxlen=max_dedupe_entries)
        self.takeover_event_ids = deque(maxlen=max_dedupe_entries)
        self.takeover_required = False
        self.takeover_acknowledgements = deque(maxlen=max_dedupe_entries)
        self.duplicate_sends = 0
        self.duplicate_acks = 0
        self._lock = threading.RLock()

    def _mark_execution_unknown(self, message_id, record, reason, now_wall=None):
        if record["status"] != "inflight":
            return None
        timestamp = self.wall_clock() if now_wall is None else now_wall
        record["status"] = "outcome_unknown"
        record["outcome_unknown_at"] = timestamp
        self._remove_from_queue(record["message"]["recipient"], message_id)
        event = {
            "event_id": uuid4().hex,
            "event": "execution_outcome_unknown",
            "role": record["message"]["recipient"],
            "reason": reason,
            "message_id": message_id,
            "detected_at": timestamp,
            "takeover_required": True,
        }
        self.role_loss_events.append(event)
        self.takeover_event_history.append(event)
        self.takeover_event_ids.append(event["event_id"])
        self.takeover_required = True
        return event

    def _mark_role_lost(self, role, session, now, reason):
        if not session or not session["active"]:
            return None
        session["active"] = False
        unknown_execution_ids = []
        pending_message_ids = []
        for message_id, record in self.messages.items():
            if record["message"]["recipient"] != role or record["status"] != "inflight":
                continue
            pending_message_ids.append(message_id)
            if record["message"].get("execution_intent") is True:
                self._mark_execution_unknown(
                    message_id, record, "agent_lost_with_execution_inflight:" + reason
                )
                unknown_execution_ids.append(message_id)
        event = {
            "event_id": uuid4().hex,
            "event": "agent_lost",
            "role": role,
            "session_id": session["session_id"],
            "reason": reason,
            "detected_at": self.wall_clock(),
            "pending_message_ids": pending_message_ids,
            "execution_outcome_unknown_ids": unknown_execution_ids,
            "takeover_required": True,
        }
        self.role_loss_events.append(event)
        self.takeover_event_history.append(event)
        self.takeover_event_ids.append(event["event_id"])
        self.takeover_required = True
        return event

    def _active_session(self, role, session_id, now):
        if not isinstance(role, str):
            return None
        session = self.sessions.get(role)
        if not session or not session["active"] or session["session_id"] != session_id:
            return None
        if now - session["last_seen"] >= self.heartbeat_timeout_seconds:
            self._mark_role_lost(role, session, now, "heartbeat_timeout")
            return None
        # Any authenticated operation also refreshes liveness; idle workers must
        # call heartbeat() from their own event loop within the timeout.
        session["last_seen"] = now
        return session

    def _role_is_active(self, role, now):
        session = self.sessions.get(role)
        if not session or not session["active"]:
            return False
        if now - session["last_seen"] >= self.heartbeat_timeout_seconds:
            self._mark_role_lost(role, session, now, "heartbeat_timeout")
            return False
        return True

    def drain_role_loss_events(self):
        with self._lock:
            events = list(self.role_loss_events)
            self.role_loss_events.clear()
            return copy.deepcopy(events)

    def pending_takeover_events(self):
        with self._lock:
            pending_ids = set(self.takeover_event_ids)
            return copy.deepcopy([
                event for event in self.takeover_event_history
                if event["event_id"] in pending_ids
            ])

    def reconcile_unknown_executions(
        self, *, operator, reason, resolution, message_ids=None,
        evidence_ref=None, new_episode_id=None,
    ):
        if not isinstance(operator, str) or not operator.strip():
            raise ValueError("operator must be nonempty")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be nonempty")
        if not isinstance(resolution, str) or resolution not in {"confirmed_executed", "confirmed_not_executed", "new_episode"}:
            raise ValueError("Unsupported execution reconciliation resolution")
        if resolution == "new_episode":
            if not isinstance(new_episode_id, str) or not new_episode_id.strip():
                raise ValueError("new_episode_id is required for new-episode reconciliation")
            selected_ids = None
        else:
            if not isinstance(evidence_ref, str) or not evidence_ref.strip():
                raise ValueError("evidence_ref is required for an execution outcome reconciliation")
            if (not isinstance(message_ids, (list, tuple)) or not message_ids
                    or any(not isinstance(item, str) or not item.strip() for item in message_ids)):
                raise ValueError("Explicit message_ids are required for execution outcome reconciliation")
            selected_ids = set(message_ids)
        with self._lock:
            unknown_ids = {
                message_id for message_id, record in self.messages.items()
                if record["status"] == "outcome_unknown"
            }
            if selected_ids is None:
                selected_ids = unknown_ids
            missing = selected_ids - unknown_ids
            if missing:
                raise MessageBusError(
                    "Only currently unknown execution messages can be reconciled: "
                    + ", ".join(sorted(missing))
                )
            reconciled = []
            for message_id in selected_ids:
                record = self.messages[message_id]
                record["status"] = "reconciled"
                record["reconciliation"] = {
                    "operator": operator.strip(),
                    "reason": reason.strip(),
                    "resolution": resolution,
                    "evidence_ref": evidence_ref,
                    "new_episode_id": new_episode_id,
                    "reconciled_at": self.wall_clock(),
                }
                reconciled.append(message_id)
            self._prune_message_history()
            return {"resolution": resolution, "message_ids": sorted(reconciled)}

    def acknowledge_takeover(self, *, operator, reason):
        if not isinstance(operator, str) or not operator.strip():
            raise ValueError("operator must be nonempty")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be nonempty")
        with self._lock:
            if not self.takeover_required:
                raise MessageBusError("No pending transport takeover")
            unresolved = [
                message_id for message_id, row in self.messages.items()
                if row["status"] == "outcome_unknown"
            ]
            if unresolved:
                raise MessageBusError(
                    "Unknown execution outcomes must be reconciled before takeover acknowledgement: "
                    + ", ".join(unresolved)
                )
            offline = sorted(role for role in self.roles if not self._role_is_active(role, self.clock()))
            if offline:
                raise MessageBusError(
                    "All required agent roles must be registered before takeover acknowledgement: "
                    + ", ".join(offline)
                )
            record = {
                "operator": operator.strip(),
                "reason": reason.strip(),
                "acknowledged_at": self.wall_clock(),
                "events": list(self.takeover_event_ids),
            }
            self.takeover_acknowledgements.append(record)
            self.takeover_event_ids.clear()
            self.role_loss_events.clear()
            self.takeover_required = False
            return copy.deepcopy(record)

    def _remove_from_queue(self, role, message_id):
        try:
            self.queues[role].remove(message_id)
        except ValueError:
            pass

    def _prune_message_history(self):
        while len(self.message_order) > self.max_dedupe_entries:
            removable = None
            for message_id in self.message_order:
                record = self.messages.get(message_id)
                if record is None or record["status"] in {"acked", "expired", "reconciled"}:
                    removable = message_id
                    break
            if removable is None:
                break
            try:
                self.message_order.remove(removable)
            except ValueError:
                pass
            self.messages.pop(removable, None)
            self.message_fingerprints.pop(removable, None)

    def _expire_messages(self, now_mono, now_wall):
        for message_id, record in self.messages.items():
            if record["status"] in {"acked", "expired", "outcome_unknown", "reconciled"}:
                continue
            if now_wall >= record["message"]["expires_at"]:
                if (record["status"] == "inflight"
                        and record["message"].get("execution_intent") is True):
                    self._mark_execution_unknown(
                        message_id, record, "execution_message_expired_while_inflight", now_wall
                    )
                else:
                    record["status"] = "expired"
                    record["expired_at"] = now_wall
                self._remove_from_queue(record["message"]["recipient"], message_id)
        self._prune_message_history()

    def sweep(self):
        with self._lock:
            now = self.clock()
            now_wall = self.wall_clock()
            for role in tuple(self.sessions):
                self._role_is_active(role, now)
            self._expire_messages(now, now_wall)

    def _message_fingerprint(self, message):
        fields = (
            "message_id", "sender", "recipient", "kind", "correlation_id",
            "task_id", "subtask_id", "attempt", "episode_id", "state_version",
            "execution_intent", "payload",
        )
        return hashlib.sha256(_canonical_bytes({key: message.get(key) for key in fields})).hexdigest()

    def _validate_message(self, message, sender, now_wall):
        if not isinstance(message, dict):
            raise ValueError("message must be an object")
        _nonempty(message.get("message_id"), "message_id")
        _nonempty(message.get("correlation_id"), "correlation_id")
        _nonempty(message.get("task_id"), "task_id")
        _nonempty(message.get("kind"), "kind", 64)
        if message.get("sender") != sender:
            raise ValueError("message sender does not match registered role")
        recipient = message.get("recipient")
        if not isinstance(recipient, str) or recipient not in self.roles:
            raise ValueError("unknown message recipient")
        if type(message.get("attempt")) is not int or message["attempt"] < 1:
            raise ValueError("attempt must be a positive integer")
        state_version = message.get("state_version")
        if state_version is not None and (type(state_version) is not int or state_version < 0):
            raise ValueError("state_version must be a nonnegative integer or null")
        episode_id = message.get("episode_id")
        if episode_id is not None:
            _nonempty(episode_id, "episode_id")
        subtask_id = message.get("subtask_id")
        if subtask_id is not None:
            _nonempty(subtask_id, "subtask_id")
        execution_intent = message.get("execution_intent", False)
        if type(execution_intent) is not bool:
            raise ValueError("execution_intent must be boolean")
        payload = message.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object")
        try:
            encoded = _canonical_bytes(message)
        except (TypeError, ValueError, RecursionError) as error:
            raise ValueError("message must contain finite JSON values") from error
        if len(encoded) > self.max_frame:
            raise ValueError("message exceeds maximum frame size")
        created_at = message.get("created_at")
        expires_at = message.get("expires_at")
        for name, value in (("created_at", created_at), ("expires_at", expires_at)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise ValueError(f"{name} must be a finite timestamp")
        if created_at > now_wall + 1.0:
            raise ValueError("created_at is too far in the future")
        if expires_at <= now_wall or expires_at > now_wall + self.max_message_ttl_seconds:
            raise ValueError("message expiry is outside the permitted TTL")
        return recipient

    def _dispatch(self, request, now, now_wall):
        operation = request.get("operation")
        role = request.get("role")
        if operation == "register":
            if not isinstance(role, str) or role not in self.roles:
                return {"status": "unknown_role"}
            current = self.sessions.get(role)
            if current and current["active"]:
                if now - current["last_seen"] < self.heartbeat_timeout_seconds:
                    return {"status": "identity_in_use"}
                self._mark_role_lost(role, current, now, "heartbeat_timeout")
            session_id = uuid4().hex
            self.sessions[role] = {
                "session_id": session_id,
                "last_seen": now,
                "active": True,
            }
            return {"status": "registered", "session_id": session_id}

        session_id = request.get("session_id")
        session = self._active_session(role, session_id, now)
        if session is None:
            return {"status": "session_expired_or_invalid"}

        if operation == "heartbeat":
            session["last_seen"] = now
            return {"status": "heartbeat_ack", "role": role, "last_seen": now}

        if operation == "unregister":
            has_inflight = any(
                row["message"]["recipient"] == role and row["status"] == "inflight"
                for row in self.messages.values()
            )
            if has_inflight:
                self._mark_role_lost(role, session, now, "unregister_with_inflight_message")
            else:
                session["active"] = False
            return {"status": "unregistered", "role": role}

        if operation == "send":
            message = request.get("message")
            try:
                recipient = self._validate_message(message, role, now_wall)
            except ValueError as error:
                return {"status": "invalid_message", "reason": str(error)}
            if not self._role_is_active(recipient, now):
                return {"status": "recipient_unavailable", "recipient": recipient}
            if message.get("execution_intent") is True and self.takeover_required:
                return {"status": "takeover_required", "recipient": recipient}
            message_id = message["message_id"]
            fingerprint = self._message_fingerprint(message)
            previous = self.message_fingerprints.get(message_id)
            if previous is not None:
                if previous != fingerprint:
                    return {"status": "conflicting_duplicate", "message_id": message_id}
                self.duplicate_sends += 1
                return {"status": "duplicate", "message_id": message_id, "accepted": True}
            queue = self.queues[recipient]
            pending = sum(
                1 for item in queue
                if self.messages.get(item, {}).get("status") in {"queued", "inflight"}
            )
            if pending >= self.max_pending_per_role:
                return {"status": "recipient_queue_full", "recipient": recipient}
            self.messages[message_id] = {
                "message": copy.deepcopy(message),
                "status": "queued",
                "delivery_id": None,
                "delivery_attempt": 0,
                "delivered_at": None,
                "session_id": None,
            }
            self.message_fingerprints[message_id] = fingerprint
            self.message_order.append(message_id)
            queue.append(message_id)
            self._prune_message_history()
            return {"status": "accepted", "message_id": message_id, "accepted": True}

        if operation == "receive":
            queue = self.queues[role]
            for message_id in tuple(queue):
                record = self.messages.get(message_id)
                if record is None or record["status"] in {"acked", "expired", "outcome_unknown", "reconciled"}:
                    continue
                if record["message"].get("execution_intent") is True and self.takeover_required:
                    continue
                if record["status"] == "inflight":
                    if record["message"].get("execution_intent") is True:
                        if (record["session_id"] == session_id
                                and now - record["delivered_at"] < self.delivery_lease_seconds):
                            # Do not hand the same unacknowledged execution intent
                            # back on every poll. Once its lease expires, the result
                            # is unknown and must be reconciled rather than replayed.
                            continue
                        self._mark_execution_unknown(
                            message_id, record, "execution_delivery_lease_expired_or_session_changed"
                        )
                        continue
                    elif record["session_id"] == session_id:
                        if now - record["delivered_at"] < self.delivery_lease_seconds:
                            # Keep the in-flight delivery invisible to this session
                            # until ACK or lease expiry; otherwise a second receive()
                            # can make one queued task look like two deliveries.
                            continue
                        delivery_id = None
                    else:
                        # Non-execution coordination messages are at-least-once.
                        delivery_id = None
                else:
                    delivery_id = None
                if delivery_id is None:
                    record["delivery_id"] = uuid4().hex
                    record["delivery_attempt"] += 1
                    record["delivered_at"] = now
                    record["session_id"] = session_id
                    record["status"] = "inflight"
                message = copy.deepcopy(record["message"])
                message["delivery_id"] = record["delivery_id"]
                message["delivery_attempt"] = record["delivery_attempt"]
                return {"status": "message", "message": message}
            return {"status": "empty"}

        if operation == "ack":
            # For execution_intent messages, the receiver must ack only after
            # B's gateway has durably recorded the execution outcome.
            message_id = request.get("message_id")
            delivery_id = request.get("delivery_id")
            if not isinstance(message_id, str) or not isinstance(delivery_id, str):
                return {"status": "invalid_ack"}
            record = self.messages.get(message_id)
            if record is None:
                return {"status": "unknown_message"}
            if record["status"] == "acked":
                self.duplicate_acks += 1
                return {"status": "duplicate_ack", "message_id": message_id}
            if (record["status"] != "inflight"
                    or record["message"]["recipient"] != role
                    or record["session_id"] != session_id
                    or record["delivery_id"] != delivery_id):
                return {"status": "stale_delivery", "message_id": message_id}
            record["status"] = "acked"
            record["acked_at"] = now_wall
            record["acked_by"] = role
            self._remove_from_queue(role, message_id)
            self._prune_message_history()
            return {"status": "acked", "message_id": message_id}

        if operation == "stats":
            return self.snapshot()
        return {"status": "unknown_operation"}

    def handle(self, request):
        with self._lock:
            now = self.clock()
            now_wall = self.wall_clock()
            self._expire_messages(now, now_wall)
            if not isinstance(request, dict):
                return {"status": "invalid_request"}
            request_id = request.get("request_id")
            try:
                _nonempty(request_id, "request_id")
                fingerprint = hashlib.sha256(_canonical_bytes(request)).hexdigest()
            except (ValueError, TypeError, RecursionError):
                return {"status": "invalid_request_id"}
            cached = self.request_cache.get(request_id)
            if cached is not None:
                if cached[0] != fingerprint:
                    return {"request_id": request_id, "status": "conflicting_request_id"}
                self.request_cache.move_to_end(request_id)
                return copy.deepcopy(cached[1])
            response = self._dispatch(request, now, now_wall)
            response["request_id"] = request_id
            self.request_cache[request_id] = (fingerprint, copy.deepcopy(response))
            while len(self.request_cache) > self.max_dedupe_entries:
                self.request_cache.popitem(last=False)
            return response

    def active_roles(self):
        with self._lock:
            now = self.clock()
            return sorted(role for role in self.roles if self._role_is_active(role, now))

    def snapshot(self):
        with self._lock:
            return {
                "active_roles": self.active_roles(),
                "queued_messages": sum(row["status"] == "queued" for row in self.messages.values()),
                "inflight_messages": sum(row["status"] == "inflight" for row in self.messages.values()),
                "acked_messages": sum(row["status"] == "acked" for row in self.messages.values()),
                "expired_messages": sum(row["status"] == "expired" for row in self.messages.values()),
                "outcome_unknown_messages": sum(row["status"] == "outcome_unknown" for row in self.messages.values()),
                "reconciled_execution_messages": sum(row["status"] == "reconciled" for row in self.messages.values()),
                "duplicate_sends": self.duplicate_sends,
                "duplicate_acks": self.duplicate_acks,
                "takeover_required": self.takeover_required,
                "role_loss_event_count": len(self.role_loss_events),
            }


class _MessageClientBase:
    def __init__(self, role):
        self.role = _nonempty(role, "role", 16)
        self.session_id = None
        self.closed = False
        self._wall_clock = time.time
        self._heartbeat_thread = None
        self._heartbeat_stop = None
        self.heartbeat_error = None
        self.heartbeat_success_count = 0

    def register(self):
        response = self._request("register")
        if response.get("status") == "registered":
            self.session_id = response["session_id"]
        return response

    def heartbeat(self):
        self._ensure_open()
        return self._request("heartbeat")

    def start_heartbeat_pump(self, interval_seconds):
        self._ensure_registered()
        if (isinstance(interval_seconds, bool)
                or not isinstance(interval_seconds, (int, float))
                or not math.isfinite(interval_seconds) or interval_seconds <= 0):
            raise ValueError("interval_seconds must be finite and positive")
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            raise MessageBusError("Heartbeat pump is already running")
        self.heartbeat_error = None
        self.heartbeat_success_count = 0
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_pump_main,
            args=(float(interval_seconds),),
            name=f"l3-heartbeat-{self.role}",
            daemon=True,
        )
        self._heartbeat_thread.start()
        return {"status": "started", "role": self.role, "interval_seconds": float(interval_seconds)}

    def _heartbeat_pump_main(self, interval_seconds):
        while not self._heartbeat_stop.wait(interval_seconds):
            try:
                response = self._request("heartbeat")
                if response.get("status") != "heartbeat_ack":
                    raise MessageBusError(
                        "Heartbeat rejected: " + str(response.get("status"))
                    )
                self.heartbeat_success_count += 1
            except Exception as error:
                self.heartbeat_error = type(error).__name__ + ": " + str(error)
                return

    def stop_heartbeat_pump(self, timeout_seconds=5.0):
        thread = self._heartbeat_thread
        if thread is None:
            return
        if self._heartbeat_stop is not None:
            self._heartbeat_stop.set()
        thread.join(timeout_seconds)
        if thread.is_alive():
            raise MessageBusError("Heartbeat pump did not stop")
        self._heartbeat_thread = None
        self._heartbeat_stop = None

    def send(
        self,
        recipient,
        payload,
        *,
        kind,
        task_id,
        correlation_id,
        message_id=None,
        subtask_id=None,
        attempt=1,
        episode_id=None,
        state_version=None,
        execution_intent=False,
        ttl_seconds=10.0,
    ):
        self._ensure_registered()
        if type(execution_intent) is not bool:
            raise ValueError("execution_intent must be boolean")
        if (isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float))
                or not math.isfinite(ttl_seconds) or ttl_seconds <= 0):
            raise ValueError("ttl_seconds must be finite and positive")
        now = self._wall_clock()
        message = {
            "message_id": message_id or uuid4().hex,
            "sender": self.role,
            "recipient": recipient,
            "kind": kind,
            "correlation_id": correlation_id,
            "task_id": task_id,
            "subtask_id": subtask_id,
            "attempt": attempt,
            "episode_id": episode_id,
            "state_version": state_version,
            "execution_intent": execution_intent,
            "created_at": now,
            "expires_at": now + float(ttl_seconds),
            "payload": payload,
        }
        return self._request("send", message=message)

    def receive(self):
        self._ensure_registered()
        return self._request("receive")

    def ack(self, message_id, delivery_id):
        self._ensure_registered()
        return self._request("ack", message_id=message_id, delivery_id=delivery_id)

    def _ensure_open(self):
        if self.closed:
            raise MessageBusError("message client is closed")

    def _ensure_registered(self):
        self._ensure_open()
        if self.session_id is None:
            raise MessageBusError("register the role before using the message bus")

    def close(self, *, unregister=True):
        if self.closed:
            return
        self.stop_heartbeat_pump()
        if unregister and self.session_id is not None:
            try:
                self._request("unregister")
            except (TransportError, TransportTimeout):
                pass
        self._close_transport()
        self.closed = True

    def _request(self, operation, **fields):
        raise NotImplementedError

    def _close_transport(self):
        raise NotImplementedError


class LocalMessageClient(_MessageClientBase):
    """In-process backend implementing the same send/receive/ack contract."""

    def __init__(self, core, role):
        super().__init__(role)
        self.core = core
        # Keep deterministic local tests and simulations on the broker's clock.
        self._wall_clock = core.wall_clock

    def _request(self, operation, **fields):
        self._ensure_open()
        request = {
            "request_id": uuid4().hex,
            "operation": operation,
            "role": self.role,
            "session_id": self.session_id,
            **fields,
        }
        return self.core.handle(request)

    def _close_transport(self):
        return None


class ZmqMessageBroker:
    """ROUTER broker hosted by one thread, with optional process-local endpoints."""

    def __init__(self, *, core=None, timeout_ms=100, max_frame=MAX_FRAME, context=None):
        self.core = core or MessageRouterCore(max_frame=max_frame)
        self.timeout_ms = timeout_ms
        self.max_frame = max_frame
        self.context = context
        self.address = None
        self.error = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = None

    def start(self, timeout_seconds=5.0):
        if self._thread is not None:
            raise MessageBusError("broker can only be started once")
        self._thread = threading.Thread(target=self._serve, name="l3-zmq-broker", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout_seconds):
            raise MessageBusError("ZeroMQ broker did not become ready")
        if self.error is not None:
            raise MessageBusError(f"ZeroMQ broker failed: {self.error}")
        return self.address

    def _serve(self):
        try:
            inproc_address = f"inproc://l3-agent-broker-{uuid4().hex}" if self.context is not None else None
            with ZmqRouterEndpoint(timeout_ms=self.timeout_ms, max_frame=self.max_frame,
                                   context=self.context, inproc_address=inproc_address) as endpoint:
                self.address = endpoint.address
                self._ready.set()
                while not self._stop.is_set():
                    try:
                        identity, request = endpoint.receive()
                    except TransportTimeout:
                        self.core.sweep()
                        continue
                    except TransportError:
                        self.core.sweep()
                        continue
                    response = self.core.handle(request)
                    try:
                        endpoint.send(identity, response)
                    except (TransportError, TransportTimeout):
                        # A disconnected client retries the same request_id;
                        # the core returns its cached response without repeating work.
                        self.core.sweep()
        except Exception as error:
            self.error = type(error).__name__ + ": " + str(error)
            self._ready.set()

    def close(self, timeout_seconds=5.0):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout_seconds)
            if self._thread.is_alive():
                raise MessageBusError("ZeroMQ broker thread did not stop")


class ZmqMessageClient(_MessageClientBase):
    """DEALER client with request-ID retries and application-level deduplication."""

    def __init__(self, role, address, *, timeout_ms=1000, max_frame=MAX_FRAME, max_retries=1, context=None):
        super().__init__(role)
        if type(max_retries) is not int or max_retries < 0 or max_retries > 5:
            raise ValueError("max_retries must be between 0 and 5")
        self.address = address
        self.timeout_ms = timeout_ms
        self.max_frame = max_frame
        self.max_retries = max_retries
        self.context = context
        self.identity = f"{self.role}:{uuid4().hex}".encode("ascii")
        self.endpoint = ZmqDealerEndpoint(
            address=address,
            identity=self.identity,
            timeout_ms=timeout_ms,
            max_frame=max_frame,
            context=context,
        )

    def _reconnect(self):
        # A fresh ROUTER identity prevents a delayed response on the old
        # connection from being consumed as the reply to a later request.
        self.endpoint.close()
        self.identity = f"{self.role}:{uuid4().hex}".encode("ascii")
        self.endpoint = ZmqDealerEndpoint(
            address=self.address,
            identity=self.identity,
            timeout_ms=self.timeout_ms,
            max_frame=self.max_frame,
            context=self.context,
        )

    def _heartbeat_pump_main(self, interval_seconds):
        endpoint = None

        def connect():
            identity = f"{self.role}:heartbeat:{uuid4().hex}".encode("ascii")
            return ZmqDealerEndpoint(
                address=self.address,
                identity=identity,
                timeout_ms=min(self.timeout_ms, 500),
                max_frame=self.max_frame,
                context=self.context,
            )

        try:
            endpoint = connect()
            while not self._heartbeat_stop.wait(interval_seconds):
                request_id = uuid4().hex
                request = {
                    "request_id": request_id,
                    "operation": "heartbeat",
                    "role": self.role,
                    "session_id": self.session_id,
                }
                last_error = None
                for attempt in range(min(self.max_retries, 1) + 1):
                    try:
                        endpoint.send(request)
                        response = endpoint.receive()
                        if response.get("request_id") != request_id:
                            raise TransportError("Heartbeat response correlation mismatch")
                        if response.get("status") != "heartbeat_ack":
                            raise MessageBusError(
                                "Heartbeat rejected: " + str(response.get("status"))
                            )
                        self.heartbeat_success_count += 1
                        break
                    except TransportTimeout as error:
                        last_error = error
                        endpoint.close()
                        endpoint = connect()
                else:
                    raise TransportTimeout(
                        f"Heartbeat timed out after retries: {last_error}"
                    ) from last_error
        except Exception as error:
            self.heartbeat_error = type(error).__name__ + ": " + str(error)
        finally:
            if endpoint is not None:
                endpoint.close()

    def _request(self, operation, **fields):
        self._ensure_open()
        request_id = uuid4().hex
        request = {
            "request_id": request_id,
            "operation": operation,
            "role": self.role,
            "session_id": self.session_id,
            **fields,
        }
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                self.endpoint.send(request)
                response = self.endpoint.receive()
                if response.get("request_id") != request_id:
                    raise TransportError("ZeroMQ response correlation mismatch")
                return response
            except TransportTimeout as error:
                last_error = error
                self._reconnect()
        raise TransportTimeout(f"ZeroMQ request timed out after retries: {last_error}") from last_error

    def _close_transport(self):
        self.endpoint.close()
