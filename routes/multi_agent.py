"""
Multi-Agent 路由
────────────────
POST /multi-agent/run        → Supervisor 流式执行（SSE）
GET  /multi-agent/graph-info → 图结构
"""
import json
from typing import AsyncGenerator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

import agents
from routes._utils import serialize_message

router = APIRouter(prefix="/multi-agent")


class MultiAgentRequest(BaseModel):
    task:      str
    thread_id: str = ""


async def run_multi_agent_stream(task: str, thread_id: str) -> AsyncGenerator[str, None]:
    config = {"configurable": {"thread_id": thread_id or f"ma-{id(task)}"}}

    yield f"data: {json.dumps({'event': 'start', 'thread_id': thread_id}, ensure_ascii=False)}\n\n"

    try:
        async for chunk in agents.multi_agent_graph.astream(
            {"messages": [HumanMessage(content=task)], "next": "", "reasoning": ""},
            config=config,
        ):
            for node, update in chunk.items():
                if not update:
                    continue
                if node == "supervisor":
                    yield f"data: {json.dumps({'event': 'supervisor', 'next': update.get('next', ''), 'reasoning': update.get('reasoning', '')}, ensure_ascii=False)}\n\n"
                for msg in update.get("messages", []):
                    yield f"data: {json.dumps({'event': 'message', 'node': node, 'message': serialize_message(msg)}, ensure_ascii=False)}\n\n"

        final_state = await agents.multi_agent_graph.aget_state(config)
        final_msgs  = (final_state.values or {}).get("messages", [])
        yield f"data: {json.dumps({'event': 'done', 'history': [serialize_message(m) for m in final_msgs]}, ensure_ascii=False)}\n\n"

    except Exception as e:
        yield f"data: {json.dumps({'event': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"


@router.post("/run")
async def multi_agent_run(req: MultiAgentRequest):
    return StreamingResponse(
        run_multi_agent_stream(req.task, req.thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/graph-info")
def get_multi_agent_graph_info():
    return {
        "nodes": ["START", "supervisor", "coder", "researcher", "FINISH", "END"],
        "edges": [
            {"from": "START",      "to": "supervisor", "type": "fixed"},
            {"from": "supervisor", "to": "coder",       "type": "conditional", "label": "编程任务"},
            {"from": "supervisor", "to": "researcher",  "type": "conditional", "label": "信息查询"},
            {"from": "supervisor", "to": "FINISH",      "type": "conditional", "label": "任务完成"},
            {"from": "coder",      "to": "supervisor",  "type": "fixed",       "label": "完成后汇报"},
            {"from": "researcher", "to": "supervisor",  "type": "fixed",       "label": "完成后汇报"},
            {"from": "FINISH",     "to": "END",         "type": "fixed"},
        ],
        "subgraphs": {
            "coder":      {"nodes": ["llm", "tools"], "description": "工具: run_bash, write_file"},
            "researcher": {"nodes": ["llm", "tools"], "description": "工具: read_file, search_web"},
        },
    }
