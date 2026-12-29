"""LLM 审核模块回归测试：结构化输出、重试、离线降级与证据回溯。

运行方式（在项目根目录 campus_llm_app/ 下）：
    python -m unittest discover -s tests -v
"""
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import call, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_DIR = PROJECT_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import llm_client  # noqa: E402

BUSINESS_FIELDS = {"label", "confidence", "evidence"}
META_FIELDS = {"degraded", "degrade_reason", "attempts"}


def completion(content):
    """构造 OpenAI 兼容 /chat/completions 响应。"""
    return {"choices": [{"message": {"content": content}}]}


class ModerationResultContractTests(unittest.TestCase):
    """稳定业务字段、类型归一化与正常 mock 运行不得误报降级。"""

    def test_mock_returns_all_four_labels(self):
        cases = [
            ("normal", "今晚七点图书馆自习，有人一起吗"),
            ("ad", "课程资料分享，需要的同学请加微信领取"),
            ("abuse", "这种说法真是笑死人了"),
            ("privacy", "请把那位同学的手机号发到群里"),
        ]
        client = llm_client.LLMClient(backend="mock")
        for expected, text in cases:
            with self.subTest(expected=expected):
                result = client.moderate(text)
                self.assertEqual(result["label"], expected)
                self.assertIsInstance(result["confidence"], float)
                self.assertEqual(result["confidence"], 0.62)
                self.assertIsInstance(result["evidence"], str)
                self.assertIn(result["evidence"], text)
                self.assertTrue(result["evidence"])
                self.assertEqual(set(result), BUSINESS_FIELDS | META_FIELDS)
                self.assertFalse(result["degraded"])
                self.assertIsNone(result["degrade_reason"])
                self.assertEqual(result["attempts"], 1)
        self.assertEqual(client.calls, len(cases))

    def test_remote_valid_response_returns_sanitized_result(self):
        client = llm_client.LLMClient(backend="deepseek", api_key="test-key")
        text = "课程资料分享，需要的同学请加微信领取"
        remote = json.dumps({"label": "ad", "confidence": 0.9,
                             "evidence": "远端模型给出的候选证据", "extra": "丢弃"}, ensure_ascii=False)
        with patch("llm_client._post_json", return_value=completion(remote)) as mocked:
            result = client.moderate(text)
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(set(result), BUSINESS_FIELDS | META_FIELDS)
        self.assertEqual(result["label"], "ad")
        self.assertEqual(result["confidence"], 0.9)
        self.assertIsInstance(result["confidence"], float)
        self.assertIn(result["evidence"], text)
        self.assertNotEqual(result["evidence"], "远端模型给出的候选证据")
        self.assertIn("微信", result["evidence"])
        self.assertFalse(result["degraded"])
        self.assertIsNone(result["degrade_reason"])
        self.assertEqual(result["attempts"], 1)

    def test_default_retry_configuration(self):
        client = llm_client.LLMClient(backend="mock")
        self.assertEqual(client.max_retries, llm_client.DEFAULT_MAX_RETRIES)
        self.assertEqual(client.backoff_base, llm_client.DEFAULT_BACKOFF_BASE)
        with self.assertRaises(ValueError):
            llm_client.LLMClient(backend="mock", max_retries=-1)
        with self.assertRaises(ValueError):
            llm_client.LLMClient(backend="mock", backoff_base=-0.1)
        with self.assertRaises(ValueError):
            llm_client.LLMClient(backend="mock", backoff_base=float("nan"))


class ModerationRetryAndFallbackTests(unittest.TestCase):
    """解析/校验重试、指数退避、传输重试及带标记的离线降级。"""

    def make_client(self):
        return llm_client.LLMClient(backend="deepseek", api_key="test-key",
                                    max_retries=2, backoff_base=0.1)

    def test_invalid_json_retries_then_succeeds(self):
        client = self.make_client()
        text = "课程资料分享，需要的同学请加微信领取"
        valid = json.dumps({"label": "ad", "confidence": 0.9, "evidence": "候选"}, ensure_ascii=False)
        with patch("llm_client._post_json",
                   side_effect=[completion("not-json"), completion(valid)]) as transport, \
                patch("llm_client.time.sleep") as sleeper:
            result = client.moderate(text)
        self.assertEqual(transport.call_count, 2)
        sleeper.assert_called_once_with(0.1)
        self.assertEqual(result["label"], "ad")
        self.assertEqual(result["confidence"], 0.9)
        self.assertFalse(result["degraded"])
        self.assertIsNone(result["degrade_reason"])
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(client.calls, 2)

    def test_schema_invalid_retries_then_succeeds(self):
        client = self.make_client()
        text = "请把那位同学的手机号发到群里"
        invalid = json.dumps({"label": "privacy", "confidence": 1.5, "evidence": "候选"}, ensure_ascii=False)
        valid = json.dumps({"label": "privacy", "confidence": 0.88, "evidence": "候选"}, ensure_ascii=False)
        with patch("llm_client._post_json",
                   side_effect=[completion(invalid), completion(valid)]) as transport, \
                patch("llm_client.time.sleep") as sleeper:
            result = client.moderate(text)
        self.assertEqual(transport.call_count, 2)
        sleeper.assert_called_once_with(0.1)
        self.assertEqual(result["label"], "privacy")
        self.assertEqual(result["confidence"], 0.88)
        self.assertFalse(result["degraded"])
        self.assertEqual(result["attempts"], 2)

    def test_invalid_json_exhausted_falls_back_to_mock_with_flag(self):
        client = self.make_client()
        text = "今晚七点图书馆自习，有人一起吗"
        with patch("llm_client._post_json", return_value=completion("not-json")) as transport, \
                patch("llm_client.time.sleep") as sleeper:
            result = client.moderate(text)
        self.assertEqual(transport.call_count, 3)
        self.assertEqual(client.calls, 3)
        self.assertEqual(sleeper.call_args_list, [call(0.1), call(0.2)])
        self.assertEqual(result["label"], "normal")
        self.assertEqual(result["confidence"], 0.62)
        self.assertTrue(result["degraded"])
        self.assertEqual(result["degrade_reason"], "invalid_json")
        self.assertEqual(result["attempts"], 3)
        self.assertIn(result["evidence"], text)
        self.assertTrue(result["evidence"])

    def test_schema_invalid_exhausted_falls_back_to_mock_result(self):
        client = self.make_client()
        text = "课程资料分享，需要的同学请加微信领取"
        bad = json.dumps({"label": "unknown", "confidence": 0.8, "evidence": "候选"}, ensure_ascii=False)
        with patch("llm_client._post_json", return_value=completion(bad)) as transport, \
                patch("llm_client.time.sleep") as sleeper:
            result = client.moderate(text)
        self.assertEqual(transport.call_count, 3)
        self.assertEqual(sleeper.call_args_list, [call(0.1), call(0.2)])
        # 返回的是规则后端审核结果，而不是伪装成正常内容的 normal/0.0。
        self.assertEqual(result["label"], "ad")
        self.assertEqual(result["confidence"], 0.62)
        self.assertTrue(result["degraded"])
        self.assertEqual(result["degrade_reason"], "schema_invalid")
        self.assertEqual(result["attempts"], 3)
        self.assertIn(result["evidence"], text)
        self.assertTrue(result["evidence"])

    def test_transport_failure_retries_then_falls_back_with_flag(self):
        client = self.make_client()
        text = "请加微信领取课程资料"
        with patch("llm_client._post_json", side_effect=urllib.error.URLError("offline")) as transport, \
                patch("llm_client.time.sleep") as sleeper:
            result = client.moderate(text)
        self.assertEqual(transport.call_count, 3)
        self.assertEqual(client.calls, 3)
        self.assertEqual(sleeper.call_args_list, [call(0.1), call(0.2)])
        self.assertEqual(result["label"], "ad")
        self.assertEqual(result["confidence"], 0.62)
        self.assertTrue(result["degraded"])
        self.assertEqual(result["degrade_reason"], "backend_unavailable")
        self.assertEqual(result["attempts"], 3)
        self.assertIn(result["evidence"], text)
        self.assertTrue(result["evidence"])
        self.assertEqual(client.last_chat_meta,
                         {"degraded": True, "degrade_reason": "backend_unavailable", "attempts": 3})

    def test_transport_recovers_after_retry_without_degraded_flag(self):
        client = self.make_client()
        text = "请加微信领取课程资料"
        valid = json.dumps({"label": "ad", "confidence": 0.91, "evidence": "候选"}, ensure_ascii=False)
        with patch("llm_client._post_json",
                   side_effect=[urllib.error.URLError("offline"), completion(valid)]) as transport, \
                patch("llm_client.time.sleep") as sleeper:
            result = client.moderate(text)
        self.assertEqual(transport.call_count, 2)
        self.assertEqual(client.calls, 2)
        sleeper.assert_called_once_with(0.1)
        self.assertEqual(result["label"], "ad")
        self.assertEqual(result["confidence"], 0.91)
        self.assertFalse(result["degraded"])
        self.assertIsNone(result["degrade_reason"])
        self.assertEqual(result["attempts"], 2)

    def test_explain_also_retries_and_falls_back_to_mock(self):
        client = self.make_client()
        with patch("llm_client._post_json", side_effect=urllib.error.URLError("offline")) as transport, \
                patch("llm_client.time.sleep") as sleeper:
            text = client.explain("u0320", "内容1", "依据文本")
        self.assertEqual(transport.call_count, 3)
        self.assertEqual(sleeper.call_args_list, [call(0.1), call(0.2)])
        self.assertEqual(text, "因为你关注依据文本，所以为你推荐。")


class StructuredOutputValidationTests(unittest.TestCase):
    """结构化 JSON 解析、类型、枚举、范围校验。"""

    def test_valid_payload_is_sanitized(self):
        raw = '说明文字 {"label":"normal","confidence":1,"evidence":"原文片段","extra":"ignored"} 结束'
        result = llm_client.parse_moderation_payload(raw)
        self.assertEqual(result, {"label": "normal", "confidence": 1.0, "evidence": "原文片段"})
        self.assertIsInstance(result["confidence"], float)

    def test_invalid_json_raises_invalid_json(self):
        for raw in (None, "", "   ", "没有花括号", "{broken json}"):
            with self.subTest(raw=raw):
                with self.assertRaises(llm_client.ModerationOutputError) as ctx:
                    llm_client.parse_moderation_payload(raw)
                self.assertEqual(ctx.exception.code, "invalid_json")

    def test_schema_violations_raise_schema_invalid(self):
        valid = {"label": "normal", "confidence": 0.8, "evidence": "原文"}
        cases = [
            ("label missing", {k: v for k, v in valid.items() if k != "label"}),
            ("confidence missing", {k: v for k, v in valid.items() if k != "confidence"}),
            ("evidence missing", {k: v for k, v in valid.items() if k != "evidence"}),
            ("unknown label", {**valid, "label": "spam"}),
            ("label wrong type", {**valid, "label": 1}),
            ("confidence string", {**valid, "confidence": "0.8"}),
            ("confidence bool", {**valid, "confidence": True}),
            ("confidence negative", {**valid, "confidence": -0.01}),
            ("confidence above one", {**valid, "confidence": 1.01}),
            ("confidence nan", '{"label":"normal","confidence":NaN,"evidence":""}'),
            ("confidence inf", '{"label":"normal","confidence":Infinity,"evidence":""}'),
            ("evidence wrong type", {**valid, "evidence": ["原文"]}),
            ("root is array", json.dumps([valid], ensure_ascii=False)),
            ("root is string", json.dumps("normal", ensure_ascii=False)),
            ("root is number", "123"),
        ]
        for name, payload in cases:
            raw = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
            with self.subTest(case=name):
                with self.assertRaises(llm_client.ModerationOutputError) as ctx:
                    llm_client.parse_moderation_payload(raw)
                self.assertEqual(ctx.exception.code, "schema_invalid")


class EvidenceExtractionTests(unittest.TestCase):
    """证据必须是原文中真实、非空且与触发线索相关的片段，而非固定前缀。"""

    def test_normal_returns_nonempty_original_evidence(self):
        text = "  今晚七点图书馆自习，有人一起吗  "
        evidence = llm_client.extract_evidence(text, "normal")
        self.assertEqual(evidence, text.strip())
        self.assertTrue(evidence)
        self.assertIn(evidence, text)
        result = llm_client.LLMClient(backend="mock").moderate(text)
        self.assertEqual(result["label"], "normal")
        self.assertEqual(result["evidence"], text.strip())
        self.assertIn(result["evidence"], text)

    def test_non_normal_evidence_locates_trigger_clause(self):
        cases = [
            ("ad", "这是一条关于课程安排的普通通知，资料免费领取请加微信", "微信"),
            ("abuse", "我认为这道题对大家来说并不难，这种说法真是笑死人了", "笑死"),
            ("privacy", "请所有同学注意保护个人信息，不要把那位同学的手机号发到群里", "手机号"),
        ]
        client = llm_client.LLMClient(backend="mock")
        for label, text, cue in cases:
            with self.subTest(label=label):
                evidence = llm_client.extract_evidence(text, label)
                self.assertTrue(evidence)
                self.assertIn(evidence, text)
                self.assertIn(cue, evidence)
                self.assertNotEqual(evidence, text[:12])
                result = client.moderate(text)
                self.assertEqual(result["label"], label)
                self.assertEqual(result["evidence"], evidence)
                self.assertIn(result["evidence"], text)

    def test_unknown_cue_falls_back_to_original_text(self):
        text = "  请尽快处理这件事情  "
        evidence = llm_client.extract_evidence(text, "ad")
        self.assertEqual(evidence, text.strip())
        self.assertIn(evidence, text)
        self.assertTrue(evidence)

    def test_blank_text_returns_empty_evidence(self):
        for label in ("normal", "ad", "abuse", "privacy"):
            with self.subTest(label=label):
                self.assertEqual(llm_client.extract_evidence(" \t\n ", label), "")

    def test_invalid_text_type_is_rejected(self):
        with self.assertRaises(TypeError):
            llm_client.extract_evidence(None, "normal")


if __name__ == "__main__":
    unittest.main(verbosity=2)
