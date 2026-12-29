"""前端可解释性展示的静态契约测试（无需启动浏览器）。"""
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = PROJECT_ROOT / "app" / "static" / "index.html"


class FrontendExplainabilityContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = INDEX_HTML.read_text(encoding="utf-8")

    def test_default_demo_user_can_receive_recommendations(self):
        self.assertIn('id="uid" value="u0020"', self.html)
        self.assertNotIn('id="uid" value="u0001"', self.html)
        self.assertNotIn('id="uid" value="u0320"', self.html)

    def test_publish_result_displays_audit_evidence_and_degrade_marker(self):
        self.assertIn("审核证据：", self.html)
        self.assertIn("esc(a.evidence", self.html)
        self.assertIn("a.degraded", self.html)
        self.assertIn("离线降级", self.html)
        self.assertNotIn("${r.audit.evidence}", self.html)

    def test_recommendation_card_displays_reason(self):
        self.assertIn("推荐理由：", self.html)
        self.assertIn("esc(x.reason)", self.html)
        self.assertNotIn("${x.reason}", self.html)
        self.assertIn("暂无可推荐的新内容", self.html)

    def test_recommendation_card_displays_verifiable_evidence(self):
        self.assertIn("reasonEvidenceHtml(x.reason_evidence)", self.html)
        self.assertIn("可核验依据：", self.html)
        self.assertIn("itemknn_contributions", self.html)
        self.assertIn("cold_start_exploration", self.html)
        self.assertIn("no_positive_similarity_evidence", self.html)
        self.assertIn("fmt(c.similarity)", self.html)
        self.assertIn("fmt(c.contribution)", self.html)
        self.assertIn("esc(c.title)", self.html)
        self.assertIn("esc(c.category)", self.html)

    def test_audit_table_displays_evidence_and_status(self):
        self.assertIn("<th>审核证据</th>", self.html)
        self.assertIn("<th>审核状态</th>", self.html)
        self.assertIn("esc(x.evidence", self.html)
        self.assertIn("x.degraded?'<span class=\"tag degraded\">离线降级</span>'", self.html)

    def test_dynamic_html_is_escaped(self):
        self.assertIn("function esc(v)", self.html)
        for unsafe_interpolation in ("${x.title}", "${x.category}", "${a.label}", "${x.label}", "${c.title}", "${c.category}"):
            self.assertNotIn(unsafe_interpolation, self.html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
