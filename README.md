# LangGraph 学习项目

通过一个可运行的 Web Demo，系统学习 LangGraph 的核心概念。每个功能都有对应的前端面板，可以实时观察 Agent 的执行过程。

## 覆盖的知识点

| 概念 | 对应面板 | 核心 API |
|---|---|---|
| 单 Agent + 工具调用 | Agent | `StateGraph` · `@tool` · `bind_tools` |
| 子图（Subgraph） | Agent | `StateGraph` 嵌套编译 |
| Human-in-the-Loop | Agent | `interrupt_before` · `aupdate_state` |
| 短期记忆（会话历史） | Agent | `AsyncSqliteSaver` checkpointer |
| 长期记忆（跨会话） | Agent | `SqliteStore` · `store.put/search` |
| Multi-Agent Supervisor | Multi-Agent | `SupervisorState` · `next` 字段路由 |
| Swarm 蜂群模式 | Swarm | `Command(goto=...)` 自主移交控制权 |

## 项目结构

```
langgraph-test/
├── agents/                   # LangGraph 图定义
│   ├── base.py               # 单 Agent：工具 / 子图 / HITL / 记忆
│   ├── multi_agent.py        # Supervisor 多智能体图
│   └── swarm.py              # Swarm 蜂群图
├── routes/                   # FastAPI 路由
│   ├── base.py               # /run /approve /history /memories
│   ├── multi_agent.py        # /multi-agent/*
│   └── swarm.py              # /swarm/*
├── server.py                 # 入口：app + lifespan
├── index.html                # 前端 UI（单文件）
└── requirements.txt
```

## 快速开始

**1. 安装依赖**

```bash
pip install -r requirements.txt
```

**2. 配置 API Key**

```bash
cp .env.example .env
# 编辑 .env，填入你的 DeepSeek API Key
```

`.env` 内容：

```
DEEPSEEK_API_KEY=your_api_key_here
```

> 默认使用 [DeepSeek](https://platform.deepseek.com/) 的 `deepseek-chat` 模型（兼容 OpenAI SDK）。
> 替换为其他模型只需修改 `agents/base.py` 中的 `ChatOpenAI` 初始化参数。

**3. 启动服务**

```bash
python3 -m uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

**4. 打开浏览器**

访问 [http://localhost:8000](http://localhost:8000)

## 三个面板详解

### Agent 面板

演示单 Agent 的完整功能链路：

- **工具调用**：Agent 可调用 `run_bash`、`read_file`、`write_file` 三个工具
- **子图**：工具执行被拆成独立子图（`validate → execute`），父图感知不到内部结构
- **Human-in-the-Loop**：工具执行前暂停，用户可审批或拒绝
- **短期记忆**：同一 `thread_id` 下自动保留会话历史（SQLite 持久化）
- **长期记忆**：对话结束后自动提取用户偏好，下次对话时注入 system prompt

```
START → llm ──(有 tool_calls)──→ [tools 子图: validate→execute] → llm
             ↘(无 tool_calls)──→ save_memory → END
```

### Multi-Agent 面板

演示 **Supervisor 模式**：一个中央 Supervisor 用 LLM 决策，将任务路由给专家 Agent。

```
START → supervisor ──→ coder      (run_bash, write_file)
                   ──→ researcher (read_file, search_web)
                   ──→ FINISH → END
        ↑_________________________|  专家完成后回报
```

### Swarm 面板

演示 **Swarm 模式**：没有中央调度，Agent 通过 `Command(goto=...)` 自主移交控制权。

场景为代码评审流水线：

```
writer → reviewer ──(APPROVE)──→ tester ──(✅)──→ END
    ↑←──(REJECT)──┘                ↑←──(❌)──┘
```

## API 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/run` | 单 Agent 执行（SSE 流） |
| `POST` | `/approve/{thread_id}` | HITL 工具审批 |
| `GET`  | `/history/{thread_id}` | 获取会话历史 |
| `GET`  | `/memories/{user_id}` | 获取用户长期记忆 |
| `POST` | `/multi-agent/run` | Multi-Agent 执行（SSE 流） |
| `POST` | `/swarm/run` | Swarm 执行（SSE 流） |

## 技术栈

- **[LangGraph](https://github.com/langchain-ai/langgraph)** — Agent 图编排框架
- **[LangChain](https://github.com/langchain-ai/langchain)** — LLM 工具链
- **[FastAPI](https://fastapi.tiangolo.com/)** — 异步 Web 框架，SSE 流式响应
- **[DeepSeek](https://platform.deepseek.com/)** — LLM（兼容 OpenAI API 格式）
- **SQLite** — 短期记忆（checkpointer）+ 长期记忆（store）持久化
