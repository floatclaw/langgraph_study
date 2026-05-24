"""路由共用工具函数"""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def serialize_message(msg) -> dict:
    """把 LangChain 消息对象序列化为 JSON 可用的 dict"""
    if isinstance(msg, HumanMessage):
        return {"type": "human", "content": msg.content}
    elif isinstance(msg, AIMessage):
        return {
            "type":       "ai",
            "content":    msg.content,
            "tool_calls": [
                {"name": c["name"], "args": c["args"], "id": c["id"]}
                for c in (msg.tool_calls or [])
            ],
        }
    elif isinstance(msg, ToolMessage):
        return {"type": "tool", "content": msg.content, "tool_call_id": msg.tool_call_id}
    return {"type": "unknown", "content": str(msg)}
