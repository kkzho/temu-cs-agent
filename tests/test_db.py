"""数据访问层测试：SQL 查询、参数化防注入、画像持久化。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from temu_cs_agent import db


class TestSQLQueries(unittest.TestCase):
    def test_fetch_user(self):
        u = db.fetch_user("U1001")
        self.assertEqual(u["tier"], "high_value")
        self.assertEqual(u["language"], "zh")

    def test_fetch_order(self):
        o = db.fetch_order("ORD-8823")
        self.assertEqual(o["sku"], "SKU-2001")
        self.assertEqual(o["pay_amount"], 25.9)

    def test_fetch_orders_by_user(self):
        orders = db.fetch_orders_by_user("U1001")
        self.assertEqual(len(orders), 2)
        self.assertTrue(all(o["user_id"] == "U1001" for o in orders))

    def test_fetch_logistics_events_ordered(self):
        lg = db.fetch_logistics("ORD-9001")
        self.assertEqual(lg["carrier"], "UBI")
        self.assertEqual(len(lg["events"]), 3)
        # 事件按写入顺序（时间正序）返回
        self.assertEqual(lg["events"][0]["event"], "已发货")

    def test_product_attrs_roundtrip(self):
        p = db.fetch_product("SKU-2001")
        self.assertEqual(p["attributes"]["材质"], "100%聚酯纤维")
        self.assertFalse(p["clearance"])
        p2 = db.fetch_product("SKU-3002")
        self.assertTrue(p2["clearance"])

    def test_policy_ids_by_category(self):
        ids = db.fetch_policy_ids_by_category("jewelry_earrings")
        self.assertIn("POL-RETURN-02", ids)

    def test_sql_injection_safe(self):
        # 参数化绑定：注入串作为普通字符串处理，查不到而非报错/泄露
        self.assertIsNone(db.fetch_order("ORD-8823' OR '1'='1"))
        self.assertIsNone(db.fetch_user("U1001'; DROP TABLE users;--"))
        # 注入尝试后表仍在
        self.assertIsNotNone(db.fetch_user("U1001"))


class TestProfilePersistence(unittest.TestCase):
    def test_profile_loaded_from_db(self):
        p = db.load_profile("U1001")
        self.assertEqual(p["tier"], "high_value")
        self.assertIn("past_escalations", p)

    def test_escalation_persisted_via_sql(self):
        before = db.load_profile("U1002")["past_escalations"]
        db.incr_escalation("U1002")
        after = db.load_profile("U1002")["past_escalations"]
        self.assertEqual(after, before + 1)
        # 直接查库验证确实落库（而非内存自增）
        row = db.get_conn().execute(
            "SELECT past_escalations FROM user_profiles WHERE user_id='U1002'"
        ).fetchone()
        self.assertEqual(row[0], after)

    def test_new_user_default_profile(self):
        p = db.load_profile("U9999")
        self.assertEqual(p["tier"], "normal")
        self.assertEqual(p["past_escalations"], 0)


if __name__ == "__main__":
    unittest.main()
