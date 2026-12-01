import json
import unittest
from http.client import IncompleteRead
from urllib.parse import urlsplit

from l3_system.decision_agent import DecisionAgent
from l3_system.planning.llm_goal_parser import (
    CLARIFY, LLMClarificationRequired, LLMConfigurationError, LLMGoalParser, LLMRequestError,
)


class FakeResponse:
    def __init__(self, payload, headers=None):
        self.payload = payload
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit=-1):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class LLMGoalParserTests(unittest.TestCase):
    scope = ("inspect_state", "control_cycle")

    def parser(self, result=None, *, body=None, headers=None, finish_reason="stop", **kwargs):
        if result is None:
            result = {"intent": "inspect_state"}
        outer = {
            "model": "provider-snapshot",
            "id": "remote-123",
            "choices": [{"finish_reason": finish_reason, "message": {"content": json.dumps(result)}}],
        }
        raw = body if body is not None else json.dumps(outer).encode()
        calls = []

        def opener(request, timeout):
            calls.append((request, timeout))
            return FakeResponse(raw, headers)

        parser = LLMGoalParser(base_url="https://example.invalid/v1", model="test-model",
                               api_key="not-a-real-key", opener=opener, **kwargs)
        return parser, calls

    def test_valid_json_maps_to_existing_template_and_records_provenance(self):
        parser, calls = self.parser(model_sha256="a" * 64)
        task, receipt = DecisionAgent().create_task_from_natural_language(
            "检查一下当前状态", parser, context={"environment_id": "AtropineEnvGym"})
        self.assertEqual(task.task_type, "inspect_state")
        self.assertEqual(task.source, "llm_structured")
        self.assertEqual(task.constraints, {})
        self.assertEqual(receipt["schema_version"], "LLMPlanningReceipt/1.1")
        self.assertEqual(receipt["status"], "ready")
        self.assertEqual(receipt["model"], "test-model")
        self.assertEqual(receipt["provider_model"], "provider-snapshot")
        self.assertEqual(receipt["provider_response_id"], "remote-123")
        self.assertEqual(receipt["declared_model_sha256"], "a" * 64)
        for field in ("input_sha256", "prompt_sha256", "request_sha256", "response_sha256"):
            self.assertRegex(receipt[field], "^[a-f0-9]{64}$")
        self.assertNotIn("not-a-real-key", repr(receipt))
        request, timeout = calls[0]
        self.assertEqual(urlsplit(request.full_url).path, "/v1/chat/completions")
        self.assertEqual(timeout, 15.0)
        schema = json.loads(request.data)["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["properties"]["intent"]["enum"], ["inspect_state", CLARIFY])
        self.assertFalse(schema["additionalProperties"])

    def test_scope_and_complete_control_command_are_checked_locally(self):
        parser, calls = self.parser({"intent": "control_cycle"})
        for description, scope, reason in (
            ("执行现有的受监管仿真控制任务", ("inspect_state",), "operator_scope_denied"),
            ("不要执行仿真控制任务", self.scope, "no_supported_intent"),
            ("执行仿真控制任务，然后修改设定值", self.scope, "no_supported_intent"),
            ("帮我处理一下", self.scope, "no_supported_intent"),
        ):
            with self.subTest(description=description), self.assertRaises(LLMClarificationRequired):
                parser.parse(description, supported_task_types=scope)
            self.assertEqual(parser.last_receipt["reason"], reason)
            self.assertIsNone(parser.last_receipt["request_sha256"])
        self.assertEqual(calls, [])
        result = parser.parse("执行现有的受监管仿真控制任务。", supported_task_types=self.scope)
        self.assertEqual(result["task_type"], "control_cycle")

    def test_valid_model_intent_cannot_change_local_classification(self):
        parser, _ = self.parser({"intent": "control_cycle"}, response_format="json_object")
        with self.assertRaises(LLMRequestError):
            parser.parse("先检查状态，不运行控制", supported_task_types=self.scope)
        self.assertEqual(parser.last_receipt["reason"], "model_intent_outside_scope")

    def test_model_may_request_clarification(self):
        parser, _ = self.parser({"intent": CLARIFY})
        with self.assertRaises(LLMClarificationRequired):
            parser.parse("检查状态", supported_task_types=self.scope)
        self.assertEqual(parser.last_receipt["reason"], "model_requested_clarification")

    def test_wrong_shape_truncation_and_duplicate_fields_fail_closed(self):
        for fields in (
            {"result": {"intent": "inspect_state", "priority": 5}},
            {"result": {"intent": True}},
            {"result": {"intent": "shutdown_plant"}},
            {"body": b'{"choices":[],"choices":[]}'},
            {"body": b"not-json"},
            {"finish_reason": "length"},
        ):
            parser, _ = self.parser(**fields)
            with self.subTest(fields=fields), self.assertRaises(LLMRequestError):
                parser.parse("检查状态", supported_task_types=self.scope)
            self.assertEqual(parser.last_receipt["status"], "failed")
            self.assertNotIn("task_type", parser.last_receipt)

    def test_transport_incomplete_read_and_declared_length_are_reported(self):
        for fields, reason in (
            ({"body": IncompleteRead(b"{}", 100)}, "provider_transport_error"),
            ({"headers": {"Content-Length": "4096"}}, "incomplete_response"),
        ):
            parser, _ = self.parser(**fields)
            with self.subTest(reason=reason), self.assertRaises(LLMRequestError):
                parser.parse("检查状态", supported_task_types=self.scope)
            self.assertEqual(parser.last_receipt["reason"], reason)

    def test_invalid_endpoint_and_missing_credentials_are_rejected(self):
        for url in ("http://example.com/v1", "https://example.invalid:bad/v1", "https://@localhost/v1"):
            with self.subTest(url=url), self.assertRaises(LLMConfigurationError):
                LLMGoalParser(base_url=url, model="m", api_key="k")

    def test_context_is_bounded_and_must_be_finite_json(self):
        parser, _ = self.parser()
        for context in ({"x": float("nan")}, {"x": "a" * 5000}):
            with self.subTest(context=type(context["x"])), self.assertRaises(ValueError):
                parser.parse("检查状态", supported_task_types=self.scope, context=context)


if __name__ == "__main__":
    unittest.main()
