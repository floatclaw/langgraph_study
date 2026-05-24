"""
FastAPI 入口
─────────────
职责：
  1. 初始化持久化存储（AsyncSqliteSaver + SqliteStore）
  2. 在 lifespan 中重新编译 async_graph（注入 checkpointer + store）
  3. 挂载所有路由

路由分布：
  routes/base.py        → / /run /approve /history /memories /graph-info
  routes/multi_agent.py → /multi-agent/*
  routes/swarm.py       → /swarm/*
"""
import sqlite3
from contextlib import asynccontextmanager

# ── aiosqlite 0.20+ 移除了 is_alive，旧版 AsyncSqliteSaver 仍会调用
# ── 在导入 langgraph 前打上补丁
import aiosqlite as _aiosqlite
if not hasattr(_aiosqlite.Connection, "is_alive"):
    _aiosqlite.Connection.is_alive = lambda self: self._connection is not None

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import StateGraph, END
from langgraph.store.sqlite import SqliteStore

import agents


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时：初始化持久化层，重新编译 async_graph；关闭时：释放连接。"""
    async with AsyncSqliteSaver.from_conn_string("checkpoints.db") as checkpointer:
        agents.checkpointer = checkpointer

        store_conn = sqlite3.connect(
            "long_term_memory.db", check_same_thread=False, isolation_level=None
        )
        agents.long_term_store = SqliteStore(store_conn)

        # 用持久化组件重新编译图
        agents.async_graph = (
            StateGraph(agents.State)
            .add_node("llm",         agents.acall_llm)
            .add_node("tools",       agents.tools_subgraph)
            .add_node("save_memory", agents.save_memory)
            .set_entry_point("llm")
            .add_conditional_edges(
                "llm", agents.should_save_memory,
                {"tools": "tools", "save_memory": "save_memory"},
            )
            .add_edge("tools",       "llm")
            .add_edge("save_memory", END)
            .compile(
                checkpointer=agents.checkpointer,
                store=agents.long_term_store,
                interrupt_before=["tools"],
            )
        )

        yield

        store_conn.close()


app = FastAPI(lifespan=lifespan)

# ── 挂载路由 ─────────────────────────────────────────────────
from routes import base_router, multi_agent_router, swarm_router

app.include_router(base_router)
app.include_router(multi_agent_router)
app.include_router(swarm_router)
