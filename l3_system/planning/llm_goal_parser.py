"""Classify simulator requests within locally determined task permissions."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from datetime import datetime, timezone
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4


MAX_INPUT_CHARS = 4000
MAX_CONTEXT_BYTES = 4096
MAX_RESPONSE_BYTES = 65536
CLARIFY = "clarification_required"
TASK_DESCRIPTIONS = {
    "inspect_state": "只读检查当前仿真状态",
    "control_cycle": "运行已经配置的受监管仿真控制",
}
SYSTEM_PROMPT = (
    "Classify a single operator request for a research simulator. Output exactly "
    'one JSON object with one field named "intent". '
    'Use "inspect_state" for viewing current simulator observations, including '
    'requests to read first or not to advance. Use "control_cycle" only for an '
    "explicit affirmative command to run the configured supervised simulation "
    "control. It is allowed to require supervisor approval in that command. "
    f'Use "{CLARIFY}" for ambiguity, other operations, or conflicting requests. '
    "Choose only a value in allowed_intents. Do not answer the operator or "
    "generate settings, code, actions, priorities, or extra fields."
)
# A matching substring cannot authorize control. Only a complete affirmative
# command for a configured task is eligible.
CONTROL_COMMAND = re.compile(
    r"(?:请(?:你)?\s*)?(?:现在\s*)?(?:执行|运行|启动)\s*(?:一次\s*)?"
    r"(?:现有(?:的)?\s*)?(?:受监管(?:的)?\s*)?(?:仿真\s*)?控制(?:任务|周期)?"
    r"(?:\s*[,，]?\s*并且必须由监管审核通过后才执行)?"
    r"|(?:please\s+)?(?:run|execute|start)\s+(?:the\s+)?(?:existing\s+)?"
    r"(?:supervised\s+)?(?:simulation\s+)?control\s+(?:cycle|task)(?:\s+once)?"
)
INSPECTION_REQUEST = re.compile(
    r"(?:检查|查询|查看|读取|看一看)(?:一下)?\s*(?:本仿真的\s*)?(?:当前\s*)?"
    r"(?:仿真(?:器)?(?:的)?\s*)?(?:状态|观测)"
    r"|(?:check|inspect|read|report|show|view)\s+(?:me\s+)?(?:the\s+)?"
    r"(?:current\s+)?(?:simulation\s+)?(?:state|observations?)\b"
)


class LLMConfigurationError(RuntimeError):
    pass


class LLMRequestError(RuntimeError):
    pass


class LLMClarificationRequired(ValueError):
    def __init__(self, question: str):
        self.question = question
        super().__init__(question)


def explicit_control_command(description):
    if not isinstance(description, str):
        return False
    normalized = unicodedata.normalize("NFKC", description).strip().casefold()
    return CONTROL_COMMAND.fullmatch(normalized.rstrip(".。!！").rstrip()) is not None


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


def _validate_base_url(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LLMConfigurationError("base_url must be configured")
    value = value.strip().rstrip("/")
    try:
        if any(character.isspace() or ord(character) < 32 for character in value):
            raise ValueError("invalid character")
        parts = urlsplit(value)
        host = parts.hostname
        port = parts.port
    except ValueError:
        raise LLMConfigurationError("base_url is not a valid HTTP(S) API root") from None
    if parts.scheme not in {"https", "http"} or not host or port == 0:
        raise LLMConfigurationError("base_url must be an absolute HTTP(S) URL")
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise LLMConfigurationError("base_url cannot contain credentials, query or fragment")
    if parts.scheme == "http" and host not in {"127.0.0.1", "localhost", "::1"}:
        raise LLMConfigurationError("remote LLM endpoints must use HTTPS")
    if parts.path.endswith("/chat/completions"):
        raise LLMConfigurationError("base_url must be the API root, not the endpoint path")
    return value


class _RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, new_url):
        return None


class LLMGoalParser:
    """Model output names an intent. The application owns the task template."""

    def __init__(self, *, base_url=None, model=None, api_key=None, timeout_seconds=15.0,
                 response_format=None, model_sha256=None, opener=None):
        self.base_url = _validate_base_url(base_url or os.getenv("L3_LLM_BASE_URL", ""))
        self.model = model or os.getenv("L3_LLM_MODEL", "")
        key = api_key or os.getenv("L3_LLM_API_KEY", "")
        if not isinstance(self.model, str) or not self.model.strip() or len(self.model) > 256:
            raise LLMConfigurationError("model must be a nonempty model identifier")
        if (not isinstance(key, str) or not key.strip()
                or any(ord(character) < 32 or ord(character) > 126 for character in key)):
            raise LLMConfigurationError("api_key must be configured as a valid header value")
        if (type(timeout_seconds) not in (int, float)
                or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError("timeout_seconds must be finite and positive")
        self.model = self.model.strip()
        self.api_key = key.strip()
        self.timeout_seconds = float(timeout_seconds)
        self.response_format = response_format or os.getenv("L3_LLM_RESPONSE_FORMAT", "json_schema")
        if self.response_format not in {"json_schema", "json_object"}:
            raise LLMConfigurationError("response_format must be json_schema or json_object")
        self.model_sha256 = model_sha256 or os.getenv("L3_LLM_MODEL_SHA256") or None
        if self.model_sha256 is not None and (
            not isinstance(self.model_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", self.model_sha256)
        ):
            raise LLMConfigurationError("model_sha256 must be a lowercase SHA-256 hex digest")
        self.opener = opener or build_opener(_RejectRedirect()).open
        self.last_receipt = None

    def _fail(self, reason, message):
        self.last_receipt.update(status="failed", reason=reason)
        raise LLMRequestError(message) from None

    def _clarify(self, reason):
        self.last_receipt.update(status=CLARIFY, reason=reason)
        raise LLMClarificationRequired("请明确选择只读检查，或请求运行已经配置的受监管仿真控制。")

    def _call_provider(self, body):
        request = Request(self.base_url + "/chat/completions", data=body, method="POST", headers={
            "Authorization": "Bearer " + self.api_key, "Content-Type": "application/json",
            "Accept": "application/json", "X-Request-ID": self.last_receipt["request_id"],
        })
        try:
            with self.opener(request, timeout=self.timeout_seconds) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
                content_length = getattr(response, "headers", {}).get("Content-Length")
        except HTTPError as exc:
            exc.close()
            self.last_receipt["http_status"] = exc.code
            self._fail("provider_http_error", f"模型服务返回 HTTP {exc.code}，未生成任务。")
        except (OSError, HTTPException) as exc:
            self.last_receipt["transport_error"] = type(exc).__name__
            self._fail("provider_transport_error", "模型服务连接中断或超时，未生成任务。")
        if len(raw) > MAX_RESPONSE_BYTES:
            self._fail("response_too_large", "模型响应超出长度限制，未生成任务。")
        self.last_receipt["response_sha256"] = hashlib.sha256(raw).hexdigest()
        if content_length is not None:
            try:
                declared_bytes = int(content_length)
            except (TypeError, ValueError):
                self._fail("invalid_response_length", "模型响应长度不符合协议，未生成任务。")
            if declared_bytes != len(raw):
                self._fail("incomplete_response", "模型响应未完整接收，未生成任务。")
        try:
            outer = _load_json(raw.decode("utf-8"))
            choices = outer["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("Expected one model choice")
            choice = choices[0]
            message = choice["message"]
            content = message["content"]
            if (choice.get("finish_reason") not in (None, "stop")
                    or message.get("tool_calls") or message.get("function_call")
                    or message.get("refusal") or not isinstance(content, str)):
                raise ValueError("Expected a complete text-only model response")
            for response_key, audit_key in (
                ("model", "provider_model"), ("id", "provider_response_id"),
                ("system_fingerprint", "provider_fingerprint"),
            ):
                value = outer.get(response_key)
                if isinstance(value, str) and 0 < len(value) <= 256:
                    self.last_receipt[audit_key] = value
            result = _load_json(content)
        except (KeyError, TypeError, ValueError, RecursionError):
            self._fail("invalid_provider_response", "模型响应不符合完整 JSON 契约，未生成任务。")
        if not isinstance(result, dict) or set(result) != {"intent"} or not isinstance(result["intent"], str):
            self._fail("invalid_intent_schema", "模型意图字段不符合契约，未生成任务。")
        return result["intent"]

    def parse(self, description, *, supported_task_types, context=None):
        self.last_receipt = None
        if not isinstance(description, str) or not description.strip() or len(description) > MAX_INPUT_CHARS:
            raise ValueError("请提供不超过 4000 字符的任务描述。")
        supported = tuple(supported_task_types)
        if (not supported or any(not isinstance(item, str) or item not in TASK_DESCRIPTIONS for item in supported)
                or len(set(supported)) != len(supported)):
            raise ValueError("supported_task_types must contain unique simulator task types")
        context = {} if context is None else context
        if not isinstance(context, dict):
            raise ValueError("context must be an object")
        try:
            context_data = json.dumps(context, ensure_ascii=False, allow_nan=False).encode("utf-8")
            description_data = description.encode("utf-8")
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("planning input must be finite UTF-8 JSON") from exc
        if len(context_data) > MAX_CONTEXT_BYTES:
            raise ValueError("context exceeds the configured size limit")

        self.last_receipt = {
            "schema_version": "LLMPlanningReceipt/1.1",
            "provider": "openai-compatible-chat-completions", "model": self.model,
            "declared_model_sha256": self.model_sha256, "request_id": str(uuid4()),
            "input_sha256": hashlib.sha256(description_data).hexdigest(),
            "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
            "request_sha256": None, "response_sha256": None, "provider_model": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if explicit_control_command(description):
            eligible = "control_cycle"
        elif INSPECTION_REQUEST.search(unicodedata.normalize("NFKC", description).casefold()):
            eligible = "inspect_state"
        else:
            self._clarify("no_supported_intent")
        if eligible not in supported:
            self._clarify("operator_scope_denied")

        allowed = [eligible, CLARIFY]
        wire_format = {"type": self.response_format}
        if self.response_format == "json_schema":
            wire_format["json_schema"] = {
                "name": "l3_simulation_intent", "strict": True,
                "schema": {
                    "type": "object", "required": ["intent"], "additionalProperties": False,
                    "properties": {"intent": {"type": "string", "enum": allowed}},
                },
            }
        user = {"request": description, "allowed_intents": allowed, "context": context}
        payload = {
            "model": self.model, "temperature": 0, "max_tokens": 96, "response_format": wire_format,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user, ensure_ascii=False, allow_nan=False)},
            ],
        }
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.last_receipt["request_sha256"] = hashlib.sha256(body).hexdigest()
        intent = self._call_provider(body)
        if intent == CLARIFY:
            self._clarify("model_requested_clarification")
        if intent != eligible:
            self._fail("model_intent_outside_scope", "模型选择超出当前任务权限或明确指令，未生成任务。")
        self.last_receipt.update(status="ready", task_type=intent)
        return {
            "task_type": intent, "description": TASK_DESCRIPTIONS[intent], "priority": 3,
            "preconditions": [], "dependencies": [],
            "completion_criteria": ["all_subtasks_completed"], "constraints": {},
        }
