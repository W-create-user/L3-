import json
import unittest
from urllib.parse import urlsplit

from l3_system.decision_agent import DecisionAgent
from l3_system.planning.llm_goal_parser import (
    LLMClarificationRequired, LLMConfigurationError, LLMGoalParser, LLMRequestError,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload
    def __enter__(self): return self
    def __exit__(self, *_args): return False
    def read(self, _limit=-1): return self.payload


class LLMGoalParserTests(unittest.TestCase):
    def setUp(self):
        self.task = {
            "task_type": "inspect_state",
            "description": "检查当前仿真状态",
            "priority": 3,
            "preconditions": [],
            "dependencies": [],
            "completion_criteria": ["all_subtasks_completed"],
            "constraints": {},
        }
        self.result = {"status": "ready", "clarification_question": None, "task": self.task}

    def parser(self, result=None, *, body=None):
        outer = {"choices": [{"message": {"content": json.dumps(result or self.result, ensure_ascii=False)}}]}
        raw = body if body is not None else json.dumps(outer).encode()
        calls = []
        def opener(request, timeout):
            calls.append((request, timeout))
            return FakeResponse(raw)
        parser = LLMGoalParser(base_url="https://example.invalid/v1", model="test-model",
                               api_key="not-a-real-key", opener=opener)
        return parser, calls

    def test_valid_json_maps_only_to_existing_template_and_records_hashes(self):
        parser, calls = self.parser()
        task = parser.parse("检查一下当前状态", supported_task_types=("inspect_state", "control_cycle"))
        self.assertEqual(task["task_type"], "inspect_state")
        self.assertEqual(task["constraints"], {})
        self.assertEqual(parser.last_receipt["status"], "ready")
        self.assertEqual(len(parser.last_receipt["request_sha256"]), 64)
        self.assertEqual(len(parser.last_receipt["response_sha256"]), 64)
        self.assertEqual(urlsplit(calls[0][0].full_url).path, "/v1/chat/completions")
        self.assertEqual(calls[0][1], 15.0)

    def test_decision_agent_revalidates_and_marks_llm_source(self):
        parser, _ = self.parser()
        task, receipt = DecisionAgent().create_task_from_natural_language(
            "检查当前状态", parser, context={"environment_id": "AtropineEnvGym"})
        self.assertEqual(task.source, "llm_structured")
        self.assertEqual(task.task_type, "inspect_state")
        self.assertEqual(receipt["schema_version"], "LLMPlanningReceipt/1.0")

    def test_ambiguous_request_requires_clarification(self):
        result = {"status": "clarification_required",
                  "clarification_question": "请说明需要检查状态还是执行控制任务。",
                  "task": None}
        parser, _ = self.parser(result)
        with self.assertRaises(LLMClarificationRequired):
            parser.parse("帮我处理一下", supported_task_types=("inspect_state", "control_cycle"))
        self.assertEqual(parser.last_receipt["status"], "clarification_required")

    def test_unsupported_task_type_and_nonempty_constraints_are_rejected(self):
        for changes in ({"task_type": "shutdown_plant"}, {"constraints": {"setpoint": 15}},
                        {"preconditions": ["temperature_valid"]},
                        {"completion_criteria": ["buffer_recovered"]}):
            task = {**self.task, **changes}
            parser, _ = self.parser({"status": "ready", "clarification_question": None, "task": task})
            with self.assertRaises(LLMRequestError):
                parser.parse("执行操作", supported_task_types=("inspect_state", "control_cycle"))

    def test_invalid_priority_boolean_and_extra_field_are_rejected(self):
        variants = [
            {**self.task, "priority": True},
            {**self.task, "priority": 9},
            {**self.task, "action": [0, 0, 0, 0]},
        ]
        for task in variants:
            parser, _ = self.parser({"status": "ready", "clarification_question": None, "task": task})
            with self.assertRaises(LLMRequestError):
                parser.parse("检查状态", supported_task_types=("inspect_state", "control_cycle"))

    def test_invalid_envelope_and_non_json_content_are_rejected(self):
        for result in ({"status": "ready"}, {"status": "unknown", "clarification_question": None, "task": None}):
            parser, _ = self.parser(result)
            with self.assertRaises(LLMRequestError):
                parser.parse("检查状态", supported_task_types=("inspect_state",))
        parser, _ = self.parser(body=b"not-json")
        with self.assertRaises(LLMRequestError):
            parser.parse("检查状态", supported_task_types=("inspect_state",))

    def test_ambiguous_or_incomplete_provider_output_cannot_create_plan(self):
        text = json.dumps(self.result)
        for content, finish_reason in (
            (text.replace('"status": "ready"', '"status": "ready", "status": "ready"'), "stop"),
            (text.replace('"priority": 3', '"priority": NaN'), "stop"),
            (text, "length"),
        ):
            body = json.dumps({"choices": [{"finish_reason": finish_reason,
                                           "message": {"content": content}}]}).encode()
            parser, _ = self.parser(body=body)
            with self.subTest(content=content, reason=finish_reason), self.assertRaises(LLMRequestError):
                parser.parse("检查状态", supported_task_types=("inspect_state",))
            self.assertIsNone(parser.last_receipt)

    def test_configuration_requires_explicit_endpoint_model_and_key(self):
        with self.assertRaises(LLMConfigurationError):
            LLMGoalParser(base_url="http://example.com/v1", model="m", api_key="k")
        with self.assertRaises(LLMConfigurationError):
            LLMGoalParser(base_url="", model="m", api_key="k")

    def test_http_remote_endpoint_requires_tls(self):
        with self.assertRaises(LLMConfigurationError):
            LLMGoalParser(base_url="http://192.0.2.10/v1", model="m", api_key="k")

    def test_context_is_bounded_and_must_be_finite_json(self):
        parser, _ = self.parser()
        with self.assertRaises(ValueError):
            parser.parse("检查状态", supported_task_types=("inspect_state",), context={"x": float("nan")})
        with self.assertRaises(ValueError):
            parser.parse("检查状态", supported_task_types=("inspect_state",), context={"x": "a" * 5000})


if __name__ == "__main__":
    unittest.main()
