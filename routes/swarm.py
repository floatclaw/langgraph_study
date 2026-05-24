"""
Swarm 路由
──────────
POST /swarm/run        → Swarm 流式执行（SSE）
GET  /swarm/graph-info → 图结构
"""
import json
from typing import AsyncGenerator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

import agents
from routes._utils import serialize_message

router = APIRouter(prefix="/swarm")


class SwarmRequest(BaseModel):
    task:      str
    thread_id: str = ""


async def run_swarm_stream(task: str, thread_id: str) -> AsyncGenerator[str, None]:
    """
    Swarm SSE 流：实时输出每个 Agent 的动作和控制权移交。

    注意：swarm_graph 没有 checkpointer，不能调 aget_state(config)。
    用本地变量 final_state 在流式过程中累积最新 state，流结束后直接用。
    """
    init_state = {
        "messages":    [HumanMessage(content=task)],
        "task":        task,
        "code":        "",
        "review":      "",
        "test_result": "",
        "iteration":   0,
        "next":        "writer",
    }

    yield f"data: {json.dumps({'event': 'start', 'task': task}, ensure_ascii=False)}\n\n"

    final_state = dict(init_state)

    try:
        async for chunk in agents.swarm_graph.astream(init_state):
            for node, update in chunk.items():
                if not update:
                    continue

                # 累积最新 state（替代 aget_state）
                for k in ("code", "review", "test_result", "next"):
                    if update.get(k) is not None and update.get(k) != "":
                        final_state[k] = update[k]
                if update.get("iteration", 0) > 0:
                    final_state["iteration"] = update["iteration"]

                event_data = {
                    "event":       "step",
                    "node":        node,
                    "code":        update.get("code", ""),
                    "review":      update.get("review", ""),
                    "test_result": update.get("test_result", ""),
                    "iteration":   update.get("iteration", 0),
                    "next":        update.get("next", ""),
                }
                for msg in update.get("messages", []):
                    event_data["message"] = serialize_message(msg)
                    yield f"data: {json.dumps(event_data, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'event': 'done', 'code': final_state.get('code', ''), 'test_result': final_state.get('test_result', ''), 'iteration': final_state.get('iteration', 0)}, ensure_ascii=False)}\n\n"

    except Exception as e:
        yield f"data: {json.dumps({'event': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"


@router.post("/run")
async def swarm_run(req: SwarmRequest):
    return StreamingResponse(
        run_swarm_stream(req.task, req.thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/graph-info")
def get_swarm_graph_info():
    return {
        "nodes": ["START", "writer", "reviewer", "tester", "END"],
        "edges": [
            {"from": "START",    "to": "writer",   "type": "fixed"},
            {"from": "writer",   "to": "reviewer", "type": "command", "label": "→ reviewer"},
            {"from": "reviewer", "to": "writer",   "type": "command", "label": "REJECT → writer"},
            {"from": "reviewer", "to": "tester",   "type": "command", "label": "APPROVE → tester"},
            {"from": "tester",   "to": "writer",   "type": "command", "label": "❌ 失败 → writer"},
            {"from": "tester",   "to": "END",      "type": "command", "label": "✅ 通过 → END"},
        ],
        "note": "Swarm: 无 Supervisor，每个节点通过 Command(goto=...) 自主决定下一跳",
    }
