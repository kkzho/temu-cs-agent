"""护栏测试：政策咨询白名单、敏感执行拦截、输出扫描、引用校验。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from temu_cs_agent import guardrails


class TestInputCheck(unittest.TestCase):
    def test_policy_inquiry_allowed(self):
        # 含敏感词根但属政策咨询 → 不拦截（可走 RAG 回答）
        for q in ("退款多久到账", "退货流程是什么", "赔偿政策是怎样的",
                  "怎么申请价保"):
            self.assertIsNone(guardrails.check_input(q), q)

    def test_refund_execution_blocked(self):
        r = guardrails.check_input("你现在就给我退款，必须今天退！")
        self.assertIsNotNone(r)
        self.assertEqual(r.kind, "退款执行")

    def test_compensation_blocked(self):
        r = guardrails.check_input("衣服破了，赔我钱")
        self.assertIsNotNone(r)
        self.assertEqual(r.kind, "赔偿承诺")

    def test_price_promise_blocked(self):
        r = guardrails.check_input("降价了，我要补差价")
        self.assertIsNotNone(r)
        self.assertEqual(r.kind, "价格承诺")

    def test_english_compensation_blocked(self):
        r = guardrails.check_input("I demand compensation!")
        self.assertIsNotNone(r)


class TestOutputScan(unittest.TestCase):
    def test_clean_output_passes(self):
        self.assertEqual(
            guardrails.scan_output("退款将在3-5个工作日原路退回 [POL-REFUND-01]"), [])

    def test_overpromise_caught(self):
        v = guardrails.scan_output("好的，我一定退给您，马上退给您的账户")
        self.assertTrue(v)

    def test_citation_check(self):
        self.assertTrue(guardrails.has_citation("答案 [POL-RETURN-01]"))
        self.assertFalse(guardrails.has_citation("没有引用的答案"))


if __name__ == "__main__":
    unittest.main()
