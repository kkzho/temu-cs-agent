"""记忆测试：槽位抽取、指代消解、槽位不泄漏。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from temu_cs_agent.memory import SessionMemory


class TestSessionMemory(unittest.TestCase):
    def test_slot_extraction(self):
        s = SessionMemory("U1")
        s.add("user", "订单ORD-8823的退货问题")
        self.assertEqual(s.slots["order_id"], "ORD-8823")

    def test_reference_resolution(self):
        s = SessionMemory("U1")
        s.add("user", "订单ORD-9001到哪了")
        text, oid = s.resolve_reference("它什么时候到？")
        self.assertEqual(oid, "ORD-9001")
        self.assertIn("ORD-9001", text)

    def test_no_slot_leak_without_reference(self):
        # 无指代词的新问题，不得继承旧槽位
        s = SessionMemory("U1")
        s.add("user", "订单ORD-9001到哪了")
        _, oid = s.resolve_reference("退货政策是什么")
        self.assertIsNone(oid)

    def test_explicit_order_wins(self):
        s = SessionMemory("U1")
        s.add("user", "订单ORD-9001到哪了")
        _, oid = s.resolve_reference("查一下ORD-8823")
        self.assertEqual(oid, "ORD-8823")


if __name__ == "__main__":
    unittest.main()
