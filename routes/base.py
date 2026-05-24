"""
基础路由
────────
GET  /              → 返回 index.html
POST /run           → 单 Agent 流式执行（SSE）
POST /approve/{tid} → HITL 工具审批（批准/拒绝）
GET  /history/{tid} → 获取会话历史
DEL  /history/{tid} → 提示使用新 thread_id
GET  /memories/{uid}            → 获取用户长期记忆
DEL  /memories/{uid}/{mid}      → 删除指定记忆
GET  /graph-info    → 返回当前图结构（供前端可视化）
"""
import json
import os
from typing import AsyncGenerator

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

import agents
from routes._utils import serialize_message

router = APIRouter()


# ── 首页 ─────────────────────────────────────────────────────

@router.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(os.path.dirname(__file__), "..", "index.html")) as f:
        return f.read()


# ── 单 Agent 执行 ─────────────────────────────────────────────

class TaskRequest(BaseModel):
    task:      str
    thread_id: str = "default"
    user_id:   str = "default"


async def run_stream(task: str, thread_id: str, user_id: str = "default") -> AsyncGenerator[str, None]:
    config = {"configurable": {"thread_id": thread_id}}

    yield f"data: {json.dumps({'event': 'message', 'node': 'human', 'message': {'type': 'human', 'content': task}})}\n\n"

    try:
        async for chunk in agents.async_graph.astream(
            {"messages": [HumanMessage(content=task)], "user_id": user_id},
            config=config,
        ):
            for node, update in chunk.items():
                if not update:
                    continue
                current_state = await agents.async_graph.aget_state(config)
                input_messages = [
                    serialize_message(m)
                    for m in (current_state.values or {}).get("messages", [])
                ]
                for msg in update.get("messages", []):
                    event_data = {
                        "event":   "message",
                        "node":    node,
                        "message": serialize_message(msg),
                        "context": {"input_messages": input_messages} if node == "llm" else None,
                    }
                    yield f"data: {json.dumps(event_data, ensure_ascii=False)}\n\n"

        state = await agents.async_graph.aget_state(config)
        if state.next == ("tools",):
            last_msg = state.values["messages"][-1]
            yield f"data: {json.dumps({'event': 'interrupt', 'thread_id': thread_id, 'pending': serialize_message(last_msg)}, ensure_ascii=False)}\n\n"
        else:
            history = [serialize_message(m) for m in state.values.get("messages", [])]
            yield f"data: {json.dumps({'event': 'done', 'history': history}, ensure_ascii=False)}\n\n"

    except Exception as e:
        yield f"data: {json.dumps({'event': 'error', 'message': str(e)})}\n\n"


@router.post("/run")
async def run_agent(req: TaskRequest):
    return StreamingResponse(
        run_stream(req.task, req.thread_id, req.user_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── HITL 审批 ────────────────────────────────────────────────

class ApproveRequest(BaseModel):
    approved: bool = True


async def resume_stream(thread_id: str, approved: bool) -> AsyncGenerator[str, None]:
    config = {"configurable": {"thread_id": thread_id}}

    if not approved:
        state = await agents.async_graph.aget_state(config)
        cancel_msg = AIMessage(content="[用户已拒绝工具执行，请直接用文字回复用户。]")
        await agents.async_graph.aupdate_state(config, {"messages": [cancel_msg]})
        yield f"data: {json.dumps({'event': 'rejected'})}\n\n"
        async for chunk in agents.async_graph.astream(None, config=config):
            for node, update in chunk.items():
                if not update:
                    continue
                for msg in update.get("messages", []):
                    yield f"data: {json.dumps({'event': 'message', 'node': node, 'message': serialize_message(msg)}, ensure_ascii=False)}\n\n"
    else:
        yield f"data: {json.dumps({'event': 'approved'})}\n\n"
        async for chunk in agents.async_graph.astream(None, config=config):
            for node, update in chunk.items():
                if not update:
                    continue
                for msg in update.get("messages", []):
                    yield f"data: {json.dumps({'event': 'message', 'node': node, 'message': serialize_message(msg)}, ensure_ascii=False)}\n\n"

    state = await agents.async_graph.aget_state(config)
    history = [serialize_message(m) for m in state.values.get("messages", [])]
    yield f"data: {json.dumps({'event': 'done', 'history': history}, ensure_ascii=False)}\n\n"


@router.post("/approve/{thread_id}")
async def approve_tools(thread_id: str, req: ApproveRequest):
    return StreamingResponse(
        resume_stream(thread_id, req.approved),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── 记忆接口 ──────────────────────────────────────────────────

@router.get("/memories/{user_id}")
def get_memories(user_id: str):
    items = agents.long_term_store.search(("memories", user_id))
    return {
        "user_id":   user_id,
        "memories":  [{"id": m.key, "content": m.value["content"]} for m in items],
    }


@router.delete("/memories/{user_id}/{memory_id}")
def delete_memory(user_id: str, memory_id: str):
    agents.long_term_store.delete(("memories", user_id), memory_id)
    return {"status": "ok"}


# ── 会话历史 ──────────────────────────────────────────────────

@router.get("/history/{thread_id}")
async def get_history(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    try:
        state = await agents.async_graph.aget_state(config)
        messages = state.values.get("messages", [])
        return {"thread_id": thread_id, "messages": [serialize_message(m) for m in messages]}
    except Exception:
        return {"thread_id": thread_id, "messages": []}


@router.delete("/history/{thread_id}")
def clear_history(thread_id: str):
    return {"status": "ok", "note": "Please use a new thread_id to start fresh"}


# ── 图结构（供前端可视化）────────────────────────────────────

@router.get("/graph-info")
def get_graph_info():
    return {
        "nodes": ["START", "llm", "tools", "save_memory", "END"],
        "edges": [
            {"from": "START",       "to": "llm",         "type": "fixed"},
            {"from": "llm",         "to": "tools",        "type": "conditional", "label": "有 tool_calls"},
            {"from": "llm",         "to": "save_memory",  "type": "conditional", "label": "无 tool_calls"},
            {"from": "tools",       "to": "llm",          "type": "fixed"},
            {"from": "save_memory", "to": "END",          "type": "fixed"},
        ],
        "subgraphs": {
            "tools": {
                "nodes": ["validate", "execute"],
                "edges": [
                    {"from": "validate", "to": "execute", "type": "fixed"},
                    {"from": "execute",  "to": "END",     "type": "fixed"},
                ],
            }
        },
    }
