"""RAG 检索层测试：命中、阈值兜底、品类加成。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from temu_cs_agent.rag import KnowledgeBase


class TestRAG(unittest.TestCase):
    def setUp(self):
        self.kb = KnowledgeBase()

    def test_return_policy_hit(self):
        hits = self.kb.retrieve("连衣裙可以退货吗？退货运费谁出？")
        self.assertTrue(hits, "退货政策应被召回")
        self.assertEqual(hits[0].entry["id"], "POL-RETURN-01")

    def test_refund_timing_hit(self):
        hits = self.kb.retrieve("退款多久到账")
        self.assertTrue(hits)
        self.assertEqual(hits[0].entry["id"], "POL-REFUND-01")

    def test_exception_category_hit(self):
        hits = self.kb.retrieve("贴身内衣能退吗")
        self.assertTrue(hits)
        self.assertEqual(hits[0].entry["id"], "POL-RETURN-02")

    def test_threshold_fallback(self):
        # 知识库没有"砍价"知识 → 低于阈值 → 空结果（编排层转人工）
        hits = self.kb.retrieve("这个手机壳能给我便宜一点吗")
        self.assertEqual(hits, [], "无依据问题必须被阈值拦截")

    def test_citation_available(self):
        hits = self.kb.retrieve("退货流程是什么")
        self.assertTrue(hits)
        self.assertTrue(hits[0].entry["id"].startswith("POL-"))


if __name__ == "__main__":
    unittest.main()
