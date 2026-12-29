"""LLM 审核模块基线验证与后续改造的回归测试。

运行方式（在项目根目录 campus_llm_app/ 下）：
    python -m unittest discover -s tests -v
"""
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_DIR = PROJECT_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import llm_client  # noqa: E402


class BaselineModerationTests(unittest.TestCase):
    """改造前基线行为核对：四类标签、解析失败与传输降级。"""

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
                self.assertEqual(set(result), {"label", "confidence", "evidence"})
                self.assertIn(result["evidence"], text)

    def test_invalid_json_falls_back_to_normal_without_retry(self):
        client = llm_client.LLMClient(backend="deepseek", api_key="test-key")
        with patch.object(client, "chat", return_value="not valid json") as mocked:
            result = client.moderate("请加微信领取课程资料")
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(result, {"label": "normal", "confidence": 0.0, "evidence": ""})

    def test_transport_error_falls_back_to_mock_without_flag(self):
        client = llm_client.LLMClient(backend="deepseek", api_key="test-key")
        text = "请加微信领取课程资料"
        with patch("llm_client._post_json", side_effect=urllib.error.URLError("offline")) as mocked:
            result = client.moderate(text)
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(result["label"], "ad")
        self.assertEqual(result["confidence"], 0.62)
        self.assertEqual(result["evidence"], text[:12])
        self.assertNotIn("degraded", result)

    def test_baseline_extract_evidence_uses_fixed_prefix(self):
        text = "这是一条关于课程安排的普通通知，资料免费领取请加微信"
        self.assertEqual(llm_client.extract_evidence(text, "normal"), "")
        self.assertEqual(llm_client.extract_evidence(text, "ad"), text[:12])
        self.assertEqual(llm_client.extract_evidence(text, "privacy"), text[:12])


if __name__ == "__main__":
    unittest.main(verbosity=2)
