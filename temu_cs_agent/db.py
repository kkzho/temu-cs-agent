"""数据访问层（DAL）：业务数据全部走 SQLite SQL 查询。

架构纪律（面试要点）：
  - 业务数据（用户/订单/商品/物流/画像）持久化在数据库，工具层只发 SQL；
  - 所有查询参数化绑定，杜绝 SQL 拼接注入；
  - 演示环境用 SQLite（零依赖）；生产替换为 MySQL/订单中台 API 时，
    只改本层，工具接口与编排逻辑不变。

初始化：首次连接自动建表并从 data/mock_db.json 导入种子数据；
也可显式执行 python -m temu_cs_agent.db --init 重建。
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from . import config

DB_FILE = config.BASE_DIR / "data" / "app.db"
SEED_FILE = config.MOCK_DB_FILE  # 种子数据（合成，仅用于初始化导入）

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id         TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    language        TEXT NOT NULL DEFAULT 'zh',
    tier            TEXT NOT NULL DEFAULT 'normal',
    registered_days INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS products (
    sku        TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    category   TEXT NOT NULL,
    price      REAL NOT NULL,
    clearance  INTEGER NOT NULL DEFAULT 0,
    attrs_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS orders (
    order_id          TEXT PRIMARY KEY,
    user_id           TEXT NOT NULL REFERENCES users(user_id),
    sku               TEXT NOT NULL REFERENCES products(sku),
    title             TEXT NOT NULL,
    pay_amount        REAL NOT NULL,
    coupon_used       REAL NOT NULL DEFAULT 0,
    status            TEXT NOT NULL,
    received_days_ago INTEGER,
    placed_days_ago   INTEGER
);
CREATE TABLE IF NOT EXISTS logistics (
    order_id TEXT PRIMARY KEY REFERENCES orders(order_id),
    carrier  TEXT NOT NULL,
    eta_days INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS logistics_events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    days_ago INTEGER NOT NULL,
    event    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_order ON logistics_events(order_id, id);
CREATE INDEX IF NOT EXISTS idx_orders_user  ON orders(user_id);
CREATE TABLE IF NOT EXISTS category_policy_map (
    category        TEXT PRIMARY KEY,
    policy_ids_json TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id          TEXT PRIMARY KEY REFERENCES users(user_id),
    tier             TEXT NOT NULL DEFAULT 'normal',
    language         TEXT NOT NULL DEFAULT 'zh',
    past_escalations INTEGER NOT NULL DEFAULT 0
);
"""

_conn: sqlite3.Connection | None = None


def get_conn() -> sqlite3.Connection:
    """模块级单连接；库文件不存在时自动初始化。"""
    global _conn
    if _conn is None:
        need_init = not DB_FILE.exists()
        _conn = sqlite3.connect(DB_FILE, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA foreign_keys = ON")
        if need_init:
            init_db(_conn)
    return _conn


def init_db(conn: sqlite3.Connection | None = None) -> None:
    """建表 + 导入种子数据（幂等：已初始化的库不重复导入）。"""
    own = conn is None
    conn = conn or get_conn()
    conn.executescript(_SCHEMA)
    if conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] > 0:
        return  # 已有数据，跳过种子导入
    seed = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    with conn:
        for uid, u in seed["users"].items():
            conn.execute(
                "INSERT INTO users(user_id,name,language,tier,registered_days) "
                "VALUES (?,?,?,?,?)",
                (uid, u["name"], u["language"], u["tier"], u["registered_days"]))
            conn.execute(
                "INSERT INTO user_profiles(user_id,tier,language,past_escalations) "
                "VALUES (?,?,?,0)", (uid, u["tier"], u["language"]))
        for sku, p in seed["products"].items():
            conn.execute(
                "INSERT INTO products(sku,title,category,price,clearance,attrs_json) "
                "VALUES (?,?,?,?,?,?)",
                (sku, p["title"], p["category"], p["price"],
                 int(p.get("clearance", False)),
                 json.dumps(p.get("attributes", {}), ensure_ascii=False)))
        for oid, o in seed["orders"].items():
            conn.execute(
                "INSERT INTO orders(order_id,user_id,sku,title,pay_amount,"
                "coupon_used,status,received_days_ago,placed_days_ago) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (oid, o["user_id"], o["sku"], o["title"], o["pay_amount"],
                 o["coupon_used"], o["status"],
                 o.get("received_days_ago"), o.get("placed_days_ago")))
        for oid, lg in seed["logistics"].items():
            conn.execute(
                "INSERT INTO logistics(order_id,carrier,eta_days) VALUES (?,?,?)",
                (oid, lg["carrier"], lg["eta_days"]))
            for ev in lg["events"]:
                conn.execute(
                    "INSERT INTO logistics_events(order_id,days_ago,event) "
                    "VALUES (?,?,?)", (oid, ev["days_ago"], ev["event"]))
        for cat, ids in seed["category_policy_map"].items():
            conn.execute(
                "INSERT INTO category_policy_map(category,policy_ids_json) "
                "VALUES (?,?)", (cat, json.dumps(ids)))
    if own:
        conn.commit()


# ----------------------------------------------------------------------
# 查询函数：全部参数化 SQL，返回结构与工具层约定一致
# ----------------------------------------------------------------------
def fetch_user(user_id: str) -> dict | None:
    row = get_conn().execute(
        "SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def fetch_order(order_id: str) -> dict | None:
    row = get_conn().execute(
        "SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    return dict(row) if row else None


def fetch_orders_by_user(user_id: str) -> list[dict]:
    rows = get_conn().execute(
        "SELECT * FROM orders WHERE user_id = ? ORDER BY order_id",
        (user_id,)).fetchall()
    return [dict(r) for r in rows]


def fetch_logistics(order_id: str) -> dict | None:
    conn = get_conn()
    head = conn.execute(
        "SELECT carrier, eta_days FROM logistics WHERE order_id = ?",
        (order_id,)).fetchone()
    if not head:
        return None
    events = conn.execute(
        "SELECT days_ago, event FROM logistics_events "
        "WHERE order_id = ? ORDER BY id", (order_id,)).fetchall()
    return {"order_id": order_id, "carrier": head["carrier"],
            "eta_days": head["eta_days"], "events": [dict(e) for e in events]}


def fetch_product(sku: str) -> dict | None:
    row = get_conn().execute(
        "SELECT * FROM products WHERE sku = ?", (sku,)).fetchone()
    if not row:
        return None
    p = dict(row)
    p["clearance"] = bool(p["clearance"])
    p["attributes"] = json.loads(p.pop("attrs_json"))
    return p


def fetch_policy_ids_by_category(category: str) -> list[str]:
    row = get_conn().execute(
        "SELECT policy_ids_json FROM category_policy_map WHERE category = ?",
        (category,)).fetchone()
    return json.loads(row["policy_ids_json"]) if row else []


# ----------------------------------------------------------------------
# 画像持久化（长期记忆落库，跨进程保留）
# ----------------------------------------------------------------------
def load_profile(user_id: str) -> dict:
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM user_profiles WHERE user_id = ?", (user_id,)).fetchone()
    if row:
        return dict(row)
    # 新用户：以 users 表基础信息建档；未注册用户不建档（外键约束 +
    # 隐私最小化：不为查无此人的 ID 落库），直接返回默认画像
    u = fetch_user(user_id)
    if u is None:
        return {"user_id": user_id, "tier": "normal", "language": "zh",
                "past_escalations": 0}
    profile = {"user_id": user_id, "tier": u["tier"],
               "language": u["language"], "past_escalations": 0}
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO user_profiles"
            "(user_id,tier,language,past_escalations) VALUES (?,?,?,?)",
            (profile["user_id"], profile["tier"], profile["language"], 0))
    return profile


def incr_escalation(user_id: str) -> None:
    conn = get_conn()
    load_profile(user_id)  # 确保画像存在
    with conn:
        conn.execute(
            "UPDATE user_profiles SET past_escalations = past_escalations + 1 "
            "WHERE user_id = ?", (user_id,))


if __name__ == "__main__":
    import sys
    if "--init" in sys.argv:
        # 强制重建：删库后重新初始化
        if DB_FILE.exists():
            DB_FILE.unlink()
        get_conn()
        print(f"数据库已初始化：{DB_FILE}")
        for t in ("users", "orders", "products", "logistics_events",
                  "user_profiles"):
            n = get_conn().execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            print(f"  {t}: {n} 行")
