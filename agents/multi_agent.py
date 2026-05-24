"""
Multi-Agent 图 — Supervisor 模式
──────────────────────────────────
架构：
  用户任务
    ↓
  supervisor（总调度，LLM 决定路由）
    ├─→ coder_agent（编写/执行代码）    子图
    ├─→ researcher_agent（查找信息）    子图
    └─→ FINISH（汇总结果，直接回复）

知识点：
  1. 每个专家 Agent 是独立子图，有自己的工具和 State
  2. Supervisor 用 LLM 决策路由，不硬编码规则
  3. 父图通过 next 字段控制路由（Supervisor 模式核心）
"""
import json as _json
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages


def _make_llm(**kwargs):
    return ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        **kwargs,
    )


# ── 专家工具 ─────────────────────────────────────────────────

from agents.base import run_bash, read_file, write_file


@tool
def search_web(query: str) -> str:
    """模拟搜索网络信息（演示用，实际可替换为真实搜索 API）"""
    return f"[模拟搜索结果] 关于 '{query}' 的信息：这是一个演示结果，实际使用时请接入真实搜索 API。"


coder_tools = [run_bash, write_file]
researcher_tools = [read_file, search_web]

coder_llm      = _make_llm().bind_tools(coder_tools)
researcher_llm = _make_llm().bind_tools(researcher_tools)


# ── 专家 Agent State ─────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ── Coder Agent 子图 ─────────────────────────────────────────

async def coder_llm_node(state: AgentState) -> AgentState:
    system = SystemMessage(content=(
        "你是一个专业的代码编写和执行专家。"
        "擅长编写 Python 代码、执行 bash 命令、创建文件。"
        "每次只做一件事，完成后报告结果。"
    ))
    response = await coder_llm.ainvoke([system] + list(state["messages"]))
    return {"messages": [response]}


async def coder_tools_node(state: AgentState) -> AgentState:
    coder_tools_map = {t.name: t for t in coder_tools}
    last = state["messages"][-1]
    results = []
    for call in last.tool_calls:
        result = await coder_tools_map[call["name"]].ainvoke(call["args"])
        results.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": results}


def _should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


coder_agent = (
    StateGraph(AgentState)
    .add_node("llm", coder_llm_node)
    .add_node("tools", coder_tools_node)
    .set_entry_point("llm")
    .add_conditional_edges("llm", _should_continue, {"tools": "tools", END: END})
    .add_edge("tools", "llm")
    .compile()
)


# ── Researcher Agent 子图 ────────────────────────────────────

async def researcher_llm_node(state: AgentState) -> AgentState:
    system = SystemMessage(content=(
        "你是一个专业的信息研究专家。"
        "擅长查找信息、读取文件内容、整理和归纳资料。"
        "每次只做一件事，完成后报告结果。"
    ))
    response = await researcher_llm.ainvoke([system] + list(state["messages"]))
    return {"messages": [response]}


async def researcher_tools_node(state: AgentState) -> AgentState:
    researcher_tools_map = {t.name: t for t in researcher_tools}
    last = state["messages"][-1]
    results = []
    for call in last.tool_calls:
        result = await researcher_tools_map[call["name"]].ainvoke(call["args"])
        results.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": results}


researcher_agent = (
    StateGraph(AgentState)
    .add_node("llm", researcher_llm_node)
    .add_node("tools", researcher_tools_node)
    .set_entry_point("llm")
    .add_conditional_edges("llm", _should_continue, {"tools": "tools", END: END})
    .add_edge("tools", "llm")
    .compile()
)


# ── Supervisor 父图 ──────────────────────────────────────────

class SupervisorState(TypedDict):
    """
    - messages  : 所有 Agent 共享的消息历史
    - next      : Supervisor 决定下一步交给谁
    - reasoning : Supervisor 的决策理由（便于调试）
    """
    messages:  Annotated[list, add_messages]
    next:      str
    reasoning: str


supervisor_llm = _make_llm()

SUPERVISOR_SYSTEM = """你是一个任务调度专家，负责把用户任务分配给合适的专家 Agent。

可用的专家：
- coder：擅长编写代码、执行 bash 命令、创建/修改文件
- researcher：擅长查找信息、读取文件内容、整理资料
- FINISH：任务已完成，直接给用户返回最终结果

规则：
1. 分析当前任务和对话历史，决定下一步交给谁
2. 每次只选一个专家
3. 当任务已经完成或只需要直接回答时，选 FINISH
4. 必须严格按 JSON 格式回复：{"next": "coder"|"researcher"|"FINISH", "reasoning": "决策理由"}
"""


async def supervisor_node(state: SupervisorState) -> SupervisorState:
    prompt_msgs = [
        SystemMessage(content=SUPERVISOR_SYSTEM),
        *state["messages"],
        HumanMessage(content="根据以上对话，决定下一步（用 JSON 格式回复）："),
    ]
    response = await supervisor_llm.ainvoke(prompt_msgs)

    try:
        text = response.content.strip()
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        decision = _json.loads(text.strip())
        next_agent = decision.get("next", "FINISH")
        reasoning  = decision.get("reasoning", "")
    except Exception:
        next_agent = "FINISH"
        reasoning  = f"JSON 解析失败，原始回复：{response.content}"

    decision_msg = SystemMessage(
        content=f"[Supervisor 决策] → {next_agent}  理由：{reasoning}"
    )
    return {"next": next_agent, "reasoning": reasoning, "messages": [decision_msg]}


def supervisor_router(state: SupervisorState) -> str:
    return state["next"]


async def finish_node(state: SupervisorState) -> SupervisorState:
    """汇总所有专家成果，生成最终回复"""
    finish_llm = _make_llm()
    msgs = [
        SystemMessage(content="根据以上所有专家的工作成果，给用户一个清晰、完整的最终回复。"),
        *state["messages"],
    ]
    response = await finish_llm.ainvoke(msgs)
    return {"messages": [response]}


# ── 构建 Supervisor 多智能体图 ────────────────────────────────

multi_agent_graph = (
    StateGraph(SupervisorState)
    .add_node("supervisor",  supervisor_node)
    .add_node("coder",       coder_agent)
    .add_node("researcher",  researcher_agent)
    .add_node("FINISH",      finish_node)
    .set_entry_point("supervisor")
    .add_conditional_edges(
        "supervisor",
        supervisor_router,
        {"coder": "coder", "researcher": "researcher", "FINISH": "FINISH"},
    )
    .add_edge("coder",      "supervisor")
    .add_edge("researcher", "supervisor")
    .add_edge("FINISH",     END)
    .compile()
)
