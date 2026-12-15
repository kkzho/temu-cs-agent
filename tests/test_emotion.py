"""情绪识别测试：分级阈值、重复投诉升级、触发词可解释。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from temu_cs_agent import emotion


class TestEmotion(unittest.TestCase):
    def test_calm(self):
        r = emotion.analyze("请问退货流程是什么？")
        self.assertEqual(r.level, "calm")

    def test_watch_level(self):
        r = emotion.analyze("你们这个处理有点慢啊，不太满意")
        self.assertIn(r.level, ("watch", "calm"))

    def test_escalate_on_strong_anger(self):
        r = emotion.analyze("你们再不解决我就投诉到12315！垃圾平台！！")
        self.assertEqual(r.level, "escalate")
        self.assertGreaterEqual(r.score, 8)
        self.assertTrue(r.triggers, "升级必须带可解释触发词")

    def test_repeat_complaint_escalates(self):
        # 单条不够升级（3分），但会话内已有 3 次投诉意图 → 加权后升级
        r = emotion.analyze("我要投诉！", session_complaints=3)
        self.assertEqual(r.level, "escalate")

    def test_complaint_intent_detected(self):
        r = emotion.analyze("我要投诉你们")
        self.assertTrue(r.is_complaint_intent)

    def test_english_anger(self):
        r = emotion.analyze("This is a scam! Unacceptable!")
        self.assertEqual(r.level, "escalate")


if __name__ == "__main__":
    unittest.main()
