"""工具能力层：订单/物流/商品/用户查询。

架构纪律（面试要点）：
  1. 模型只输出"调用意图"（工具名+参数），本模块负责校验与执行——
     参数幻觉在系统侧被拦截，而不是指望模型自觉；
  2. 实时数据（订单状态、物流轨迹）永远走工具，不靠模型记忆；
  3. 权限分级：当前全部为 read 只读；写操作（退款执行等）在生产中
     必须走人工确认通道，Agent 不开放写工具。
"""
from __future__ import annotations

import json

from . import config

with open(config.MOCK_DB_FILE, encoding="utf-8") as _f:
    DB = json.load(_f)


class ToolError(Exception):
    """工具执行错误（参数校验失败/资源不存在）。错误信息会回灌给编排层。"""


# ----------------------------------------------------------------------
# 工具注册表：名称 + 描述 + 参数 schema + 权限级别
# ----------------------------------------------------------------------
TOOLS = {
    "get_user": {
        "desc": "按用户ID查询用户基础信息",
        "schema": {"user_id": str}, "perm": "read",
    },
    "get_order": {
        "desc": "按订单号查询订单状态、商品与实付金额",
        "schema": {"order_id": str}, "perm": "read",
    },
    "list_user_orders": {
        "desc": "查询用户名下全部订单（用于用户未提供订单号时定位）",
        "schema": {"user_id": str}, "perm": "read",
    },
    "get_logistics": {
        "desc": "按订单号查询物流轨迹与预计送达",
        "schema": {"order_id": str}, "perm": "read",
    },
    "get_product": {
        "desc": "按SKU查询商品属性（材质/尺码/洗护等）",
        "schema": {"sku": str}, "perm": "read",
    },
    "get_product_policy": {
        "desc": "按SKU查询该商品适用的退换货政策ID与例外标记",
        "schema": {"sku": str}, "perm": "read",
    },
}


def validate(name: str, args: dict) -> str | None:
    """参数校验：返回错误信息（None 表示通过）。"""
    if name not in TOOLS:
        return f"未知工具 {name}"
    schema = TOOLS[name]["schema"]
    missing = [k for k in schema if k not in args]
    if missing:
        return f"缺少参数 {missing}，工具 {name} 需要 {list(schema)}"
    extra = [k for k in args if k not in schema]
    if extra:
        return f"不接受参数 {extra}，合法参数为 {list(schema)}"
    for k, typ in schema.items():
        if not isinstance(args[k], typ):
            return f"参数 {k} 类型错误，期望 {typ.__name__}"
    return None


def execute(name: str, args: dict) -> dict:
    """系统侧执行入口：先校验，再执行。"""
    err = validate(name, args)
    if err:
        raise ToolError(err)
    return _IMPL[name](**args)


# ----------------------------------------------------------------------
# Mock 后端实现（真实项目：对接订单/物流/商品中台 API）
# ----------------------------------------------------------------------
def _get_user(user_id: str) -> dict:
    u = DB["users"].get(user_id)
    if not u:
        raise ToolError(f"用户 {user_id} 不存在")
    return {"user_id": user_id, **u}


def _get_order(order_id: str) -> dict:
    o = DB["orders"].get(order_id)
    if not o:
        raise ToolError(f"订单 {order_id} 不存在")
    return {"order_id": order_id, **o}


def _list_user_orders(user_id: str) -> dict:
    orders = [{"order_id": oid, **{k: v for k, v in o.items()}}
              for oid, o in DB["orders"].items() if o["user_id"] == user_id]
    if not orders:
        raise ToolError(f"用户 {user_id} 名下无订单")
    return {"user_id": user_id, "orders": orders}


def _get_logistics(order_id: str) -> dict:
    lg = DB["logistics"].get(order_id)
    if not lg:
        raise ToolError(f"订单 {order_id} 无物流信息")
    return {"order_id": order_id, **lg}


def _get_product(sku: str) -> dict:
    p = DB["products"].get(sku)
    if not p:
        raise ToolError(f"SKU {sku} 不存在")
    return {"sku": sku, **p}


def _get_product_policy(sku: str) -> dict:
    p = DB["products"].get(sku)
    if not p:
        raise ToolError(f"SKU {sku} 不存在")
    policy_ids = DB["category_policy_map"].get(p["category"], [])
    return {
        "sku": sku,
        "title": p["title"],
        "category": p["category"],
        "clearance": p.get("clearance", False),
        "policy_ids": policy_ids,
        "note": "清仓商品不支持无理由退货" if p.get("clearance") else "",
    }


_IMPL = {
    "get_user": _get_user,
    "get_order": _get_order,
    "list_user_orders": _list_user_orders,
    "get_logistics": _get_logistics,
    "get_product": _get_product,
    "get_product_policy": _get_product_policy,
}
