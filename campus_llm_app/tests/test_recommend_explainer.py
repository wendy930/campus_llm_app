"""可核验推荐理由：证据构造、理由生成、后置校验与在线接口集成测试。"""
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_DIR = PROJECT_ROOT / "ml"
for path in (str(ML_DIR), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402
import recommend_explainer as RE  # noqa: E402


class RecommendEvidenceUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data_dir = PROJECT_ROOT / "data"
        cls.data = D.load_all(str(data_dir))
        cls.items = cls.data["items"]
        cls.R = D.build_matrix(cls.data["inter"], len(cls.data["users"]), len(cls.items))
        cls.model = RC.ItemKNN(topk=30).fit(cls.R)
        cls.S = cls.model.score(cls.R)
        cls.S_eff = RE.effective_similarity(cls.model, len(cls.items))

    def test_effective_similarity_reconstructs_scores(self):
        self.assertTrue(np.allclose(self.R @ self.S_eff, self.S, atol=1e-7))
        self.assertEqual(self.S_eff.shape, (60, 60))
        self.assertTrue(np.allclose(np.diag(self.S_eff), 0.0))
        # topk=30：每行非对角最多保留 30 个邻居，即最多 30 个非零项。
        self.assertTrue(all(int(np.count_nonzero(row)) <= 30 for row in self.S_eff))

    def test_warm_user_evidence_matches_contribution_decomposition(self):
        # u0020 -> index 19；首个推荐 i0042 -> index 41。
        i, j = 19, 41
        evidence = RE.build_reason_evidence(
            i, j, self.R, self.S_eff, self.items, top_n=3, top_k=self.model.topk)
        contrib = self.R[i] * self.S_eff[:, j]
        self.assertEqual(evidence["type"], "itemknn_contributions")
        self.assertTrue(evidence["personalized"])
        self.assertEqual(evidence["top_k"], 30)
        self.assertEqual(evidence["recommended_item"],
                         {"item_id": "i0042", "title": "内容42", "category": "社团活动"})
        self.assertEqual(evidence["user_history_count"], 32)
        self.assertEqual(evidence["positive_contributor_count"], int((contrib > 0).sum()))
        self.assertEqual(evidence["positive_contributor_count"], 28)
        self.assertAlmostEqual(evidence["total_score"], float(self.S[i, j]), places=4)
        self.assertEqual(evidence["total_score"], 12.8098)
        self.assertEqual([c["item_id"] for c in evidence["contributors"]],
                         ["i0007", "i0012", "i0017"])
        values = [c["contribution"] for c in evidence["contributors"]]
        self.assertEqual(values, sorted(values, reverse=True))
        for c in evidence["contributors"]:
            k = int(c["item_id"][1:]) - 1
            self.assertEqual(c["title"], self.items[k]["title"])
            self.assertEqual(self.R[i, k], 1.0)
            self.assertAlmostEqual(c["similarity"], float(self.S_eff[k, j]), places=4)
            self.assertAlmostEqual(c["contribution"], float(contrib[k]), places=4)
            self.assertAlmostEqual(c["share"], float(contrib[k] / contrib.sum()), places=4)
            self.assertGreater(c["contribution"], 0)
        self.assertAlmostEqual(evidence["top_contributors_share"],
                               float(contrib[[6, 11, 16]].sum() / contrib.sum()), places=4)
        self.assertAlmostEqual(
            sum(c["contribution"] for c in evidence["contributors"])
            + evidence["other_positive_contribution"],
            evidence["total_score"], places=3)
        json.dumps(evidence, ensure_ascii=False)

    def test_cold_start_evidence_is_honest_and_verifiable(self):
        # u0320 -> index 319，无任何历史交互；候选 i0060 -> index 59。
        evidence = RE.build_reason_evidence(
            319, 59, self.R, self.S_eff, self.items, top_k=self.model.topk)
        popularity = int((self.R[:, 59] > 0).sum())
        self.assertEqual(evidence["type"], "cold_start_exploration")
        self.assertFalse(evidence["personalized"])
        self.assertEqual(evidence["user_history_count"], 0)
        self.assertEqual(evidence["positive_contributor_count"], 0)
        self.assertEqual(evidence["contributors"], [])
        self.assertEqual(evidence["total_score"], 0.0)
        self.assertEqual(evidence["item_interaction_count"], popularity)
        self.assertEqual(popularity, 105)
        reason = RE.compose_reason("内容60", evidence)
        self.assertIn("暂无历史交互", reason)
        self.assertIn(str(popularity), reason)
        self.assertIn("不作为本条排序依据", reason)
        self.assertEqual(RE.validate_reason(reason, evidence)[0], True)

    def test_no_positive_similarity_falls_back_to_exploration_evidence(self):
        R = np.array([[1.0, 0.0], [0.0, 0.0]])
        S_eff = np.zeros((2, 2))
        items = [
            {"item_id": "i0001", "title": "测试历史内容", "category": "课程资料"},
            {"item_id": "i0002", "title": "测试推荐内容", "category": "社团活动"},
        ]
        evidence = RE.build_reason_evidence(0, 1, R, S_eff, items, top_k=1)
        self.assertEqual(evidence["type"], "no_positive_similarity_evidence")
        self.assertFalse(evidence["personalized"])
        self.assertEqual(evidence["user_history_count"], 1)
        self.assertEqual(evidence["positive_contributor_count"], 0)
        self.assertEqual(evidence["contributors"], [])
        reason = RE.compose_reason("测试推荐内容", evidence)
        self.assertIn("已有1条历史交互", reason)
        self.assertIn("未获得有效的相似度正贡献", reason)
        self.assertTrue(RE.validate_reason(reason, evidence)[0])

    def test_composed_reason_contains_all_evidence_anchors(self):
        evidence = RE.build_reason_evidence(19, 41, self.R, self.S_eff, self.items)
        reason = RE.compose_reason("内容42", evidence)
        self.assertLessEqual(len(reason), RE.MAX_REASON_CHARS)
        for anchor in ("内容42", "32条", "28条", "12.8098"):
            self.assertIn(anchor, reason)
        for c in evidence["contributors"]:
            self.assertIn(f"《{c['title']}》", reason)
            self.assertIn(f"{c['similarity']:.4f}", reason)
            self.assertIn(f"{c['contribution']:.4f}", reason)
        self.assertEqual(RE.validate_reason(reason, evidence),
                         (True, "grounded anchors verified"))

    def test_validator_rejects_empty_overlong_and_hallucinated_reasons(self):
        evidence = RE.build_reason_evidence(19, 41, self.R, self.S_eff, self.items)
        good = RE.compose_reason("内容42", evidence)
        self.assertFalse(RE.validate_reason(None, evidence)[0])
        self.assertFalse(RE.validate_reason("   ", evidence)[0])
        self.assertFalse(RE.validate_reason(good + "证" * RE.MAX_REASON_CHARS, evidence)[0])
        self.assertFalse(RE.validate_reason("这款内容很受欢迎，推荐给你。", evidence)[0])
        self.assertFalse(RE.validate_reason(good.replace("0.6528", "0.9999"), evidence)[0])
        self.assertFalse(RE.validate_reason(good.replace("《内容7》", "《不存在的内容》"), evidence)[0])
        self.assertFalse(RE.validate_reason(good.replace("12.8098", "99.9999"), evidence)[0])


class GroundedLLMExplainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data_dir = PROJECT_ROOT / "data"
        cls.data = D.load_all(str(data_dir))
        cls.items = cls.data["items"]
        cls.R = D.build_matrix(cls.data["inter"], len(cls.data["users"]), len(cls.items))
        model = RC.ItemKNN(topk=30).fit(cls.R)
        cls.S_eff = RE.effective_similarity(model, len(cls.items))
        cls.evidence = RE.build_reason_evidence(19, 41, cls.R, cls.S_eff, cls.items)
        cls.expected = RE.compose_reason("内容42", cls.evidence)

    def test_mock_explain_uses_grounded_evidence_without_network(self):
        client = llm_client.LLMClient(backend="mock")
        reason = client.explain("u0020", "内容42", "旧模板依据", evidence=self.evidence)
        self.assertEqual(reason, self.expected)
        self.assertEqual(client.calls, 1)
        self.assertEqual(client.last_explain_meta, {
            "grounded": True, "model_output_accepted": True,
            "used_fallback": False, "degraded": False,
            "validation": "grounded anchors verified",
        })

    def test_remote_valid_grounded_output_is_accepted(self):
        client = llm_client.LLMClient(backend="deepseek", api_key="test-key")
        response = {"choices": [{"message": {"content": self.expected}}]}
        with patch("llm_client._post_json", return_value=response) as transport:
            reason = client.explain("u0020", "内容42", "依据", evidence=self.evidence)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(reason, self.expected)
        self.assertEqual(client.calls, 1)
        self.assertTrue(client.last_explain_meta["model_output_accepted"])
        self.assertFalse(client.last_explain_meta["used_fallback"])
        self.assertFalse(client.last_explain_meta["degraded"])

    def test_remote_hallucinated_output_is_replaced_by_verified_fallback(self):
        client = llm_client.LLMClient(backend="deepseek", api_key="test-key")
        bad = "这款内容很受欢迎，推荐给你。"
        response = {"choices": [{"message": {"content": bad}}]}
        with patch("llm_client._post_json", return_value=response) as transport:
            reason = client.explain("u0020", "内容42", "依据", evidence=self.evidence)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(reason, self.expected)
        self.assertNotEqual(reason, bad)
        self.assertTrue(RE.validate_reason(reason, self.evidence)[0])
        meta = client.last_explain_meta
        self.assertTrue(meta["used_fallback"])
        self.assertFalse(meta["model_output_accepted"])
        self.assertFalse(meta["degraded"])
        self.assertIn("missing", meta["validation"])

    def test_remote_unavailable_falls_back_to_grounded_reason(self):
        client = llm_client.LLMClient(backend="deepseek", api_key="test-key",
                                      max_retries=2, backoff_base=0.0)
        with patch("llm_client._post_json", side_effect=urllib.error.URLError("offline")) as transport:
            reason = client.explain("u0020", "内容42", "依据", evidence=self.evidence)
        self.assertEqual(transport.call_count, 3)
        self.assertEqual(reason, self.expected)
        self.assertTrue(RE.validate_reason(reason, self.evidence)[0])
        self.assertTrue(client.last_explain_meta["used_fallback"])
        self.assertTrue(client.last_explain_meta["degraded"])
        self.assertEqual(client.last_explain_meta["validation"], "backend_degraded")


class RecommendationAPIGroundedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app.main as main_app
        cls.main_app = main_app
        cls.main_app._warm()

    def test_each_warm_recommendation_exposes_verifiable_evidence(self):
        self.main_app.clear_caches()
        calls_before = self.main_app.ENGINE["llm"].calls
        body = self.main_app._recommend_body("u0020", 10)
        out = json.loads(body.decode("utf-8"))
        self.assertEqual(len(out), 10)
        self.assertEqual(self.main_app.ENGINE["llm"].calls - calls_before, 10)
        titles = set()
        for row in out:
            self.assertEqual(set(row), {"item_id", "title", "category", "score", "reason", "reason_evidence"})
            ev = row["reason_evidence"]
            self.assertEqual(ev["type"], "itemknn_contributions")
            self.assertTrue(ev["personalized"])
            self.assertEqual(ev["user_history_count"], 32)
            self.assertEqual(ev["recommended_item"]["item_id"], row["item_id"])
            self.assertEqual(row["score"], ev["total_score"])
            self.assertEqual(len(ev["contributors"]), 3)
            self.assertTrue(RE.validate_reason(row["reason"], ev)[0])
            for c in ev["contributors"]:
                self.assertIn(f"《{c['title']}》", row["reason"])
                self.assertIn(f"{c['similarity']:.4f}", row["reason"])
                self.assertGreater(c["contribution"], 0)
            titles.add(row["title"])
        self.assertEqual(len(titles), 10)
        # 同类别不同物品的理由也必须引用不同的证据内容，而非固定模板。
        self.assertGreater(len({row["reason"] for row in out}), 1)
        # 缓存命中不重复调用解释器，且返回内容一致。
        calls_after_first = self.main_app.ENGINE["llm"].calls
        self.assertEqual(self.main_app._recommend_body("u0020", 10), body)
        self.assertEqual(self.main_app.ENGINE["llm"].calls, calls_after_first)

    def test_cold_start_api_returns_exploration_evidence(self):
        self.main_app.clear_caches()
        out = json.loads(self.main_app._recommend_body("u0320", 5).decode("utf-8"))
        self.assertEqual(len(out), 5)
        for row in out:
            ev = row["reason_evidence"]
            self.assertEqual(ev["type"], "cold_start_exploration")
            self.assertFalse(ev["personalized"])
            self.assertEqual(row["score"], 0.0)
            self.assertEqual(ev["contributors"], [])
            self.assertEqual(ev["user_history_count"], 0)
            self.assertEqual(ev["item_interaction_count"],
                             int((self.main_app.R[:, int(row["item_id"][1:]) - 1] > 0).sum()))
            self.assertTrue(RE.validate_reason(row["reason"], ev)[0])
            self.assertIn("暂无历史交互", row["reason"])

    def test_fully_interacted_user_still_returns_empty(self):
        self.main_app.clear_caches()
        self.assertEqual(json.loads(self.main_app._recommend_body("u0001", 5).decode("utf-8")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
