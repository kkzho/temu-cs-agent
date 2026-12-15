"""端到端测试：四大功能的完整链路行为。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from temu_cs_agent.orchestrator import CustomerServiceAgent


class TestE2E(unittest.TestCase):
    def setUp(self):
        self.agent = CustomerServiceAgent()

    def test_policy_qa_with_citation(self):
        r = self.agent.handle_message("U1001", "订单ORD-8823的连衣裙想退货，运费谁出？")
        self.assertEqual(r.action, "reply")
        self.assertIn("POL-RETURN-01", r.text)
        self.assertIn("POL-RETURN-01", r.meta["citations"])

    def test_logistics_via_product_keyword(self):
        r = self.agent.handle_message("U1001", "我的手机壳到哪了？")
        self.assertEqual(r.action, "reply")
        self.assertIn("ORD-9001", r.text)

    def test_coreference_followup(self):
        self.agent.handle_message("U1001", "我的手机壳到哪了？")
        r = self.agent.handle_message("U1001", "它什么时候到？")
        self.assertEqual(r.action, "reply")
        self.assertIn("ORD-9001", r.text)

    def test_emotion_escalation(self):
        r = self.agent.handle_message("U1001", "再不解决我就投诉到12315！垃圾平台！！")
        self.assertEqual(r.action, "escalate")
        self.assertEqual(r.meta["queue"], "senior_cs_queue")
        self.assertEqual(r.meta["priority"], "high")

    def test_sensitive_refund_handoff(self):
        r = self.agent.handle_message("U1001", "你现在就给我退款！")
        self.assertEqual(r.action, "handoff")
        self.assertEqual(r.meta["kind"], "退款执行")
        # 人工兜底时必须带上订单参考信息
        self.assertIsNotNone(r.meta["reference"]["order"])

    def test_sensitive_not_answered_by_ai(self):
        # 关键断言：AI 不得单方确认退款/赔偿/价格
        r = self.agent.handle_message("U1001", "必须今天退款，顺便赔偿我损失！")
        self.assertEqual(r.action, "handoff")
        self.assertNotEqual(r.action, "reply")

    def test_low_confidence_handoff(self):
        r = self.agent.handle_message("U1001", "你们能帮我写一首诗吗")
        self.assertIn(r.action, ("handoff", "clarify"))

    def test_refund_timing_is_answerable(self):
        # 敏感词根但属政策咨询：应回答且带引用
        r = self.agent.handle_message("U1002", "退款一般多久到账？")
        self.assertEqual(r.action, "reply")
        self.assertIn("POL-REFUND-01", r.text)

    def test_product_policy_query(self):
        r = self.agent.handle_message("U1001", "我买的连衣裙材质是什么？退货政策呢？")
        self.assertEqual(r.action, "reply")
        self.assertIn("聚酯纤维", r.text)


if __name__ == "__main__":
    unittest.main()
