"""
Swarm 图 — 蜂群/平等协作模式
──────────────────────────────
核心思想：
  没有中央 Supervisor，Agent 自己决定把控制权交给谁。
  用 Command(goto="agent_name") 显式移交，形成动态路由。

场景：代码评审流水线
  writer   → 根据任务（或反馈）编写/修改代码
  reviewer → 评审代码，REJECT 打回 writer，APPROVE 交 tester
  tester   → 运行代码，失败打回 writer，通过则结束

关键 API：
  Command(goto="node", update={...})  ← 节点返回此对象控制下一跳
  图所有节点平等，不需要 Supervisor
"""
import os
import re
import subprocess
import tempfile
from typing import Annotated, TypedDict

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.types import Command as LGCommand


def _make_llm():
    return ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com",
        api_key=os.environ["DEEPSEEK_API_KEY"],
    )


# ── Swarm 共享 State ─────────────────────────────────────────

class SwarmState(TypedDict):
    """
    - messages    : 对话历史（追加语义）
    - task        : 原始任务描述
    - code        : 当前最新代码
    - review      : reviewer 的评审意见
    - test_result : tester 的测试结果
    - iteration   : 已迭代轮次（防止无限循环）
    - next        : 当前控制权持有者（方便调试）
    """
    messages:    Annotated[list, add_messages]
    task:        str
    code:        str
    review:      str
    test_result: str
    iteration:   int
    next:        str


# ── Writer Agent ─────────────────────────────────────────────

async def writer_agent(state: SwarmState) -> LGCommand:
    """根据任务（或评审/测试反馈）编写/修改代码，移交给 reviewer。"""
    llm = _make_llm()
    iteration = state.get("iteration", 0) + 1
    review    = state.get("review", "")
    test_res  = state.get("test_result", "")
    prev_code = state.get("code", "")

    if not prev_code:
        instruction = f"请根据以下任务编写 Python 代码：\n{state['task']}"
    else:
        feedback = []
        if review:
            feedback.append(f"评审意见：{review}")
        if test_res and "失败" in test_res:
            feedback.append(f"测试结果：{test_res}")
        instruction = (
            "请根据以下反馈修改代码：\n" + "\n".join(feedback) +
            f"\n\n当前代码：\n```python\n{prev_code}\n```"
        )

    msgs = [
        SystemMessage(content=(
            "你是一个 Python 代码编写专家。"
            "只输出代码块，不要额外解释。"
            "代码必须用 ```python ... ``` 包裹。"
        )),
        HumanMessage(content=instruction),
    ]
    response = await llm.ainvoke(msgs)

    code_match = re.search(r"```python\s*(.*?)```", response.content, re.DOTALL)
    new_code = code_match.group(1).strip() if code_match else response.content.strip()

    log_msg = SystemMessage(
        content=f"[Writer 第{iteration}轮] 已编写代码（{len(new_code.splitlines())} 行）"
    )
    return LGCommand(
        goto="reviewer",
        update={
            "code":        new_code,
            "review":      "",
            "test_result": "",
            "iteration":   iteration,
            "next":        "reviewer",
            "messages":    [log_msg],
        },
    )


# ── Reviewer Agent ───────────────────────────────────────────

async def reviewer_agent(state: SwarmState) -> LGCommand:
    """评审代码质量。REJECT → writer；APPROVE → tester；超 3 轮强制放行。"""
    llm       = _make_llm()
    code      = state.get("code", "")
    iteration = state.get("iteration", 1)

    msgs = [
        SystemMessage(content=(
            "你是一个严格的代码评审专家。"
            "评审代码是否符合：1)有正确的函数定义 2)有基本的错误处理 3)逻辑正确。\n"
            "如果代码有严重问题，回复格式：REJECT: <具体问题>\n"
            "如果代码可以接受，回复格式：APPROVE: <简短评价>"
        )),
        HumanMessage(content=f"请评审以下代码：\n```python\n{code}\n```"),
    ]
    response    = await llm.ainvoke(msgs)
    review_text = response.content.strip()

    # 超过 3 轮迭代，强制放行避免死循环
    if iteration >= 3 and not review_text.startswith("APPROVE"):
        log_msg = SystemMessage(content=f"[Reviewer] 已迭代 {iteration} 轮，强制放行")
        return LGCommand(
            goto="tester",
            update={"review": review_text, "next": "tester", "messages": [log_msg]},
        )

    log_msg = SystemMessage(content=f"[Reviewer] {review_text[:120]}")
    if review_text.startswith("REJECT"):
        return LGCommand(
            goto="writer",
            update={"review": review_text, "next": "writer", "messages": [log_msg]},
        )
    return LGCommand(
        goto="tester",
        update={"review": review_text, "next": "tester", "messages": [log_msg]},
    )


# ── Tester Agent ─────────────────────────────────────────────

async def tester_agent(state: SwarmState) -> LGCommand:
    """在沙箱中运行代码。成功 → END；失败 → writer。"""
    code = state.get("code", "")

    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            ["python3", tmp_path],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            test_result = f"✅ 运行成功\n输出：{result.stdout[:300]}"
            goto_next   = END
        else:
            test_result = f"❌ 运行失败\n错误：{result.stderr[:300]}"
            goto_next   = "writer"
    except subprocess.TimeoutExpired:
        test_result = "❌ 超时（10s）"
        goto_next   = "writer"
    finally:
        import os as _os
        _os.unlink(tmp_path)

    log_msg = SystemMessage(content=f"[Tester] {test_result[:150]}")
    return LGCommand(
        goto=goto_next,
        update={"test_result": test_result, "next": str(goto_next), "messages": [log_msg]},
    )


# ── 构建 Swarm 图 ─────────────────────────────────────────────
#
# 特点：
#   1. 所有节点平等，没有 Supervisor
#   2. 每个节点返回 Command(goto=...) 自己决定下一跳
#   3. 图只需要声明节点，边由 Command 动态决定

swarm_graph = (
    StateGraph(SwarmState)
    .add_node("writer",   writer_agent)
    .add_node("reviewer", reviewer_agent)
    .add_node("tester",   tester_agent)
    .set_entry_point("writer")
    .compile()
)
