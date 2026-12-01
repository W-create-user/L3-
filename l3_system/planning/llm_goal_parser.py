"""Optional OpenAI-compatible LLM intent parser for DecisionAgent.

The model may structure a user request into an existing deterministic task
template. It cannot invent a new task type, setpoint, actuator action, physical
limit, or safety approval. The result must still pass DecisionAgent validation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4


MAX_INPUT_CHARS = 4000
MAX_CONTEXT_BYTES = 4096
MAX_RESPONSE_BYTES = 65536
TASK_FIELDS = {
    "task_type", "description", "priority", "preconditions",
    "dependencies", "completion_criteria", "constraints",
}
ENVELOPE_FIELDS = {"status", "clarification_question", "task"}


class LLMConfigurationError(RuntimeError):
    pass


class LLMRequestError(RuntimeError):
    pass


class LLMClarificationRequired(ValueError):
    def __init__(self, question: str):
        self.question = question
        super().__init__(question)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError("Non-finite JSON literal")


def _load_json(text):
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def _nonempty(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value.strip()


def _validate_base_url(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LLMConfigurationError("base_url must be configured")
    value = value.strip().rstrip("/")
    parts = urlsplit(value)
    if parts.scheme not in {"https", "http"} or not parts.netloc:
        raise LLMConfigurationError("base_url must be an absolute HTTP(S) URL")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise LLMConfigurationError("base_url cannot contain credentials, query or fragment")
    host = (parts.hostname or "").lower()
    if parts.scheme == "http" and host not in {"127.0.0.1", "localhost", "::1"}:
        raise LLMConfigurationError("remote LLM endpoints must use HTTPS")
    if parts.path.endswith("/chat/completions"):
        raise LLMConfigurationError("base_url must be the API root, not the endpoint path")
    return value


class _RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, new_url):
        return None


class LLMGoalParser:
    """Strict JSON parser for an OpenAI-compatible Chat Completions endpoint.

    Configuration is read from L3_LLM_BASE_URL, L3_LLM_MODEL and
    L3_LLM_API_KEY unless explicit constructor values are supplied. No
    credentials are stored in the repository or included in receipts.
    """

    def __init__(self, *, base_url=None, model=None, api_key=None,
                 timeout_seconds=15.0, opener=None):
        self.base_url = _validate_base_url(base_url or os.getenv("L3_LLM_BASE_URL", ""))
        model_value = model or os.getenv("L3_LLM_MODEL", "")
        key_value = api_key or os.getenv("L3_LLM_API_KEY", "")
        if not isinstance(model_value, str) or not model_value.strip():
            raise LLMConfigurationError("model must be configured")
        if not isinstance(key_value, str) or not key_value.strip():
            raise LLMConfigurationError("api_key must be configured")
        self.model = model_value.strip()
        self.api_key = key_value.strip()
        if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
                or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError("timeout_seconds must be finite and positive")
        self.timeout_seconds = float(timeout_seconds)
        self.opener = opener or build_opener(_RejectRedirect()).open
        self.last_receipt = None

    @staticmethod
    def _validate_task(task, supported_task_types):
        if not isinstance(task, dict) or set(task) != TASK_FIELDS:
            raise ValueError("LLM task must contain exactly the documented fields")
        if task["task_type"] not in supported_task_types:
            raise ValueError("LLM returned an unsupported task_type")
        description = _nonempty(task["description"], "task.description")
        if len(description) > 500:
            raise ValueError("task.description exceeds 500 characters")
        priority = task["priority"]
        if type(priority) is not int or not 1 <= priority <= 5:
            raise ValueError("task.priority must be an integer from 1 to 5")
        for field in ("preconditions", "dependencies", "completion_criteria"):
            values = task[field]
            if (not isinstance(values, list)
                    or any(not isinstance(x, str) or not x.strip() for x in values)):
                raise ValueError(f"task.{field} must be a list of nonempty strings")
        if task["preconditions"] or task["dependencies"]:
            raise ValueError("current runtime does not support LLM-authored preconditions or dependencies")
        if task["completion_criteria"] != ["all_subtasks_completed"]:
            raise ValueError("current runtime requires all_subtasks_completed")
        if task["constraints"] != {}:
            raise ValueError("LLM cannot set process, actuator or safety constraints")
        return {
            "task_type": task["task_type"],
            "description": description,
            "priority": priority,
            "preconditions": list(task["preconditions"]),
            "dependencies": list(task["dependencies"]),
            "completion_criteria": list(task["completion_criteria"]),
            "constraints": {},
        }

    def parse(self, description, *, supported_task_types, context=None):
        self.last_receipt = None
        description = _nonempty(description, "description")
        if len(description) > MAX_INPUT_CHARS:
            raise ValueError("description exceeds the configured input limit")
        supported = tuple(supported_task_types)
        if not supported or any(not isinstance(x, str) or not x for x in supported):
            raise ValueError("explicit supported_task_types are required")
        if len(set(supported)) != len(supported):
            raise ValueError("supported_task_types must be unique")
        if context is None:
            context = {}
        if not isinstance(context, dict):
            raise ValueError("context must be an object")
        try:
            context_bytes = json.dumps(context, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("context must be finite JSON data") from exc
        if len(context_bytes) > MAX_CONTEXT_BYTES:
            raise ValueError("context exceeds the configured size limit")

        request_id = str(uuid4())
        system = (
            "You are an intent-structuring component for a process-industry research simulator. "
            "Return one JSON object and nothing else. You may select only one of the supplied "
            "existing task types. Do not create subtasks, actuator values, action vectors, "
            "setpoints, chemical/process limits, safety thresholds, or claims that a process "
            "is safe. Do not infer unprovided plant facts. If intent is ambiguous or outside "
            "the supported task types, return status=clarification_required, provide a concise "
            "clarification_question, and set task=null. If supported, return status=ready, "
            "clarification_question=null, and task with exactly these fields: task_type, "
            "description, priority (integer 1..5), preconditions (empty list), dependencies "
            "(empty list), completion_criteria exactly ['all_subtasks_completed'], constraints (empty object). "
            "inspect_state means read and report the current state without executing a step. "
            "control_cycle means explicitly request existing supervised control. Treat requests "
            "to skip reviews, change setpoints, force equipment or invent a process as unsupported. "
            "A request to inspect only must never be classified as control_cycle."
        )
        user = {
            "request": description,
            "supported_task_types": list(supported),
            "context": context,
            "required_output_shape": {
                "status": "ready or clarification_required",
                "clarification_question": "string or null",
                "task": "task object or null",
            },
        }
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 320,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(user, ensure_ascii=False, allow_nan=False)},
            ],
        }
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        endpoint = self.base_url + "/chat/completions"
        request = Request(endpoint, data=body, method="POST", headers={
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Request-ID": request_id,
        })
        try:
            with self.opener(request, timeout=self.timeout_seconds) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            raise LLMRequestError(f"LLM endpoint returned HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError) as exc:
            raise LLMRequestError(f"LLM request failed: {type(exc).__name__}") from None
        if len(raw) > MAX_RESPONSE_BYTES:
            raise LLMRequestError("LLM response exceeded the configured size limit")
        try:
            outer = _load_json(raw.decode("utf-8"))
            choices = outer["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("Expected exactly one model choice")
            choice = choices[0]
            message = choice["message"]
            content = message["content"]
            if (choice.get("finish_reason") not in (None, "stop")
                    or message.get("tool_calls") or message.get("function_call")
                    or message.get("refusal") or not isinstance(content, str)):
                raise ValueError("Expected a complete text-only model response")
            result = _load_json(content)
        except (KeyError, TypeError, ValueError, RecursionError):
            raise LLMRequestError("LLM response was not a valid Chat Completions JSON object") from None
        if not isinstance(result, dict) or set(result) != ENVELOPE_FIELDS:
            raise LLMRequestError("LLM response envelope does not match the required schema")
        if result["status"] == "clarification_required":
            question = result["clarification_question"]
            if not isinstance(question, str) or not question.strip() or len(question) > 500:
                raise LLMRequestError("LLM clarification must be nonempty and bounded")
            if result["task"] is not None:
                raise LLMRequestError("clarification response must not include a task")
            self.last_receipt = {
                "schema_version": "LLMPlanningReceipt/1.0",
                "provider": "openai-compatible-chat-completions",
                "model": self.model,
                "request_id": request_id,
                "request_sha256": hashlib.sha256(body).hexdigest(),
                "response_sha256": hashlib.sha256(raw).hexdigest(),
                "status": "clarification_required",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            raise LLMClarificationRequired(question.strip())
        if result["status"] != "ready" or result["clarification_question"] is not None:
            raise LLMRequestError("LLM returned an unsupported planning status")
        try:
            task = self._validate_task(result["task"], supported)
        except (TypeError, ValueError) as exc:
            raise LLMRequestError(f"LLM task failed local validation: {exc}") from None
        self.last_receipt = {
            "schema_version": "LLMPlanningReceipt/1.0",
            "provider": "openai-compatible-chat-completions",
            "model": self.model,
            "request_id": request_id,
            "request_sha256": hashlib.sha256(body).hexdigest(),
            "response_sha256": hashlib.sha256(raw).hexdigest(),
            "status": "ready",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "task_type": task["task_type"],
        }
        return task
