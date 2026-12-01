"""项目2 · AI Agent（智能体）：让大模型调用工具

核心：Function Calling（函数调用）。模型根据用户问题，自己决定调用哪个工具、传什么参数。
三个工具：计算器 / 日期查询 / 知识库检索

运行：python agent.py
"""
import json
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).parent / ".env")

llm = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url="https://api.deepseek.com")
MODEL = "deepseek-chat"


# ---- 1. 定义工具（给模型看的"说明书"）----
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算一个数学表达式，例如 3*5+2",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "要计算的数学表达式"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_date",
            "description": "获取今天的日期",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "在知识库中搜索与问题相关的内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要搜索的问题或关键词"}
                },
                "required": ["query"],
            },
        },
    },
]


# ---- 2. 工具的真实实现 ----
KNOWLEDGE = {
    "RAG": "RAG 是检索增强生成，先查资料再回答。",
    "embedding": "Embedding 是把文本转成向量，语义近的向量也近。",
    "agent": "Agent 是让大模型调用外部工具来完成任务。",
    "大模型": "大语言模型的本质是预测下一个 token。",
}


def calculator(expression):
    # 注意：eval 有安全风险（会执行任意代码），生产环境要换成安全的数学解析器
    return str(eval(expression))


def get_date():
    return datetime.now().strftime("%Y-%m-%d")


def search_knowledge(query):
    for key, val in KNOWLEDGE.items():
        if key.lower() in query.lower():
            return val
    return "知识库里没有找到相关内容"


def execute_tool(name, args):
    if name == "calculator":
        return calculator(args["expression"])
    if name == "get_date":
        return get_date()
    if name == "search_knowledge":
        return search_knowledge(args["query"])
    return f"未知工具：{name}"


# ---- 3. Agent 循环（核心）----
def agent(question):
    messages = [{"role": "user", "content": question}]

    # 第一轮：把问题 + 工具清单交给模型
    resp = llm.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
    msg = resp.choices[0].message

    if msg.tool_calls:
        # 模型决定要调用工具
        messages.append(msg)  # 把模型的 tool_call 消息追加进去
        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            result = execute_tool(name, args)
            print(f"  🔧 调用工具 {name}({args}) → {result}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

        # 第二轮：把工具结果给模型，让它生成最终回答
        resp2 = llm.chat.completions.create(model=MODEL, messages=messages)
        return resp2.choices[0].message.content
    else:
        # 模型直接回答，没调工具
        return msg.content


if __name__ == "__main__":
    print("AI Agent 已就绪，试试这些问题：")
    print("  - 3乘以5加2等于多少？")
    print("  - 今天是几号？")
    print("  - 什么是RAG？")
    print("  - 你好呀（不需要工具）\n")

    while True:
        q = input("你问: ").strip()
        if q.lower() in ("exit", "quit", "q"):
            print("再见！")
            break
        if not q:
            continue
        print("\n===== Agent 回答 =====")
        print(agent(q))
        print()
