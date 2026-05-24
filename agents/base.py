"""
基础单 Agent 图
────────────────
功能：
  - 工具：run_bash / read_file / write_file
  - 子图：tools_subgraph（validate → execute）
  - 长期记忆：save_memory 节点 + SqliteStore
  - 短期记忆：AsyncSqliteSaver checkpointer
  - Human-in-the-Loop：interrupt_before=["tools"]
"""
import os
import sqlite3
import subprocess
from typing import Annotated, TypedDict

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.store.sqlite import SqliteStore


# ── State ────────────────────────────────────────────────────

class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str


# ── Tools ────────────────────────────────────────────────────

@tool
def run_bash(command: str) -> str:
    """Run a bash command and return its output."""
    result = subprocess.run(
        command, shell=True, capture_output=True, text=True, timeout=30
    )
    output = result.stdout
    if result.returncode != 0:
        output += f"\nSTDERR: {result.stderr}"
    return output or "(no output)"


@tool
def read_file(path: str) -> str:
    """Read the contents of a file."""
    try:
        with open(path) as f:
            return f.read()
    except Exception as e:
        return f"Error: {e}"


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file."""
    try:
        with open(path, "w") as f:
            f.write(content)
        return f"Written to {path}"
    except Exception as e:
        return f"Error: {e}"


tools = [run_bash, read_file, write_file]
tools_by_name = {t.name: t for t in tools}

llm = ChatOpenAI(
    model="deepseek-chat",
    base_url="https://api.deepseek.com",
    api_key=os.environ["DEEPSEEK_API_KEY"],
).bind_tools(tools)


# ── LLM 节点 ─────────────────────────────────────────────────

async def acall_llm(state: State, config: RunnableConfig, *, store) -> State:
    user_id = state.get("user_id", "default")

    # 从长期记忆读取该用户的记忆
    memories = store.search(("memories", user_id))
    memory_text = "\n".join(f"- {m.value['content']}" for m in memories)

    messages = state["messages"]
    if memory_text:
        system_msg = SystemMessage(
            content=f"关于当前用户，你记得以下信息：\n{memory_text}\n\n请在回答时参考这些记忆。"
        )
        messages = [system_msg] + list(messages)

    response = await llm.ainvoke(messages)
    return {"messages": [response]}


# ── 记忆保存节点 ─────────────────────────────────────────────

async def save_memory(state: State, config: RunnableConfig, *, store) -> State:
    """对话结束后，让 LLM 提取值得记住的信息写入 Store"""
    import uuid
    user_id = state.get("user_id", "default")
    recent = state["messages"][-6:]
    recent_text = "\n".join(
        f"{m.__class__.__name__}: {m.content[:200]}" for m in recent if m.content
    )

    extract_prompt = f"""根据以下对话，提取用户的偏好、背景、重要信息（如姓名、职业、习惯等）。
如果没有值得记住的内容，只回复：无。
否则每条记忆单独一行，以 '- ' 开头，简洁表达。

对话：
{recent_text}"""

    result = await llm.ainvoke([HumanMessage(content=extract_prompt)])
    text = result.content.strip()

    if text and text != "无":
        for line in text.splitlines():
            line = line.strip().lstrip("- ").strip()
            if line:
                store.put(("memories", user_id), str(uuid.uuid4()), {"content": line})

    return {}


def should_save_memory(state: State) -> str:
    """只有对话正常结束时（llm 不再调工具）才触发记忆保存"""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "save_memory"


# ── Tools 子图 ───────────────────────────────────────────────
#
# 知识点：
#   1. 子图拥有自己独立的 State（ToolsState）
#   2. 父图通过共享字段 "messages" 衔接输入/输出
#   3. 子图单独编译，不需要 checkpointer
#   4. 父图感知不到子图内部结构，只当作普通节点

class ToolsState(TypedDict):
    messages: Annotated[list, add_messages]


async def validate_tool_call(state: ToolsState) -> ToolsState:
    """校验工具调用参数（可在此做安全检查、参数补全等）"""
    return {}  # 透传，不修改


async def execute_tools(state: ToolsState) -> ToolsState:
    """实际执行工具调用"""
    last = state["messages"][-1]
    results = []
    for call in last.tool_calls:
        result = await tools_by_name[call["name"]].ainvoke(call["args"])
        results.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": results}


tools_subgraph = (
    StateGraph(ToolsState)
    .add_node("validate", validate_tool_call)
    .add_node("execute", execute_tools)
    .set_entry_point("validate")
    .add_edge("validate", "execute")
    .add_edge("execute", END)
    .compile()
)


# ── 全局 checkpointer / store（占位，lifespan 中替换为持久化版本）──

checkpointer = MemorySaver()

_store_conn = sqlite3.connect("long_term_memory.db", check_same_thread=False)
long_term_store = SqliteStore(_store_conn)


# ── 异步图（供 FastAPI 使用）────────────────────────────────

async_graph = (
    StateGraph(State)
    .add_node("llm", acall_llm)
    .add_node("tools", tools_subgraph)
    .add_node("save_memory", save_memory)
    .set_entry_point("llm")
    .add_conditional_edges(
        "llm", should_save_memory,
        {"tools": "tools", "save_memory": "save_memory"}
    )
    .add_edge("tools", "llm")
    .add_edge("save_memory", END)
    .compile(
        checkpointer=checkpointer,
        store=long_term_store,
        interrupt_before=["tools"],
    )
)
