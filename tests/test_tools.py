"""工具层测试：参数校验拦截、正常执行、错误处理。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from temu_cs_agent import tools


class TestToolValidation(unittest.TestCase):
    def test_unknown_tool(self):
        with self.assertRaises(tools.ToolError):
            tools.execute("hack_refund", {})

    def test_missing_param(self):
        with self.assertRaises(tools.ToolError) as ctx:
            tools.execute("get_order", {})
        self.assertIn("缺少参数", str(ctx.exception))

    def test_extra_param_rejected(self):
        # 模拟参数幻觉：模型在正确参数之外编造了不存在的参数名
        with self.assertRaises(tools.ToolError) as ctx:
            tools.execute("get_order", {"order_id": "ORD-8823",
                                        "order_no": "ORD-8823"})
        self.assertIn("不接受参数", str(ctx.exception))

    def test_wrong_type(self):
        with self.assertRaises(tools.ToolError):
            tools.execute("get_order", {"order_id": 8823})


class TestToolExecution(unittest.TestCase):
    def test_get_order(self):
        r = tools.execute("get_order", {"order_id": "ORD-8823"})
        self.assertEqual(r["sku"], "SKU-2001")
        self.assertEqual(r["status"], "delivered")

    def test_get_logistics(self):
        r = tools.execute("get_logistics", {"order_id": "ORD-9001"})
        self.assertEqual(r["carrier"], "UBI")
        self.assertTrue(r["events"])

    def test_product_policy_link(self):
        # 商品 → 适用政策 的链路（清仓商品带例外标记）
        r = tools.execute("get_product_policy", {"sku": "SKU-3002"})
        self.assertIn("POL-RETURN-02", r["policy_ids"])
        self.assertTrue(r["clearance"])
        self.assertIn("清仓", r["note"])

    def test_not_found(self):
        with self.assertRaises(tools.ToolError):
            tools.execute("get_order", {"order_id": "ORD-0000"})


if __name__ == "__main__":
    unittest.main()
