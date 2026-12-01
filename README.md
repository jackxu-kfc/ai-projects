# 大模型应用项目集

个人大模型应用开发项目，包含三个模块：

| 模块 | 文件 | 说明 |
|---|---|---|
| RAG 知识库问答 | `rag_v2.py` / `api.py` / `app.py` | 检索增强生成 |
| AI Agent 智能体 | `agent.py` | Function Calling 调用工具 |
| API 调用封装 | `api_wrapper.py` | 重试 + 限流 + 批量 |

---

## 一、RAG 知识库问答系统

基于**检索增强生成（RAG）**的知识库问答系统，实现「文档解析 → 切块 → 向量检索 → 带引用生成」的完整流程。

- 支持 txt / md / pdf / docx 多格式文档解析
- 重叠切分（overlap chunking）、BGE 向量化、Chroma 向量存储与检索
- 「仅基于资料回答 + 无资料拒答」策略缓解大模型幻觉
- 三种使用方式：命令行 / FastAPI 接口 / Streamlit 网页

**架构：**

```
文档 → 解析 → 切块 → 向量化 → 存入 Chroma
                                ↓
问题 → 向量化 → 检索 top-k → 拼 prompt → DeepSeek 生成 → 带引用回答
```

## 二、AI Agent 智能体

基于 **Function Calling** 的单 Agent，模型能根据用户问题**自主判断**调用哪个工具、传什么参数。

- 三个工具：计算器、日期查询、知识库检索
- 实现「决策 → 调用工具 → 观察结果 → 生成回答」的 ReAct 循环

## 三、API 调用封装

生产级的 API 调用封装，解决批量调用、限流、异常重试、稳定性问题。

- **指数退避重试** + 随机抖动
- **限流器**控制每秒请求次数
- **批量调用**，单个失败不影响整体

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置密钥

复制 `.env.example` 为 `.env`，填入你的 API Key：

```
LLM_API_KEY=你的 DeepSeek key
EMB_API_KEY=你的硅基流动 key
```

### 3. 运行

```bash
python rag_v2.py               # RAG 命令行版
uvicorn api:app --reload       # RAG 的 FastAPI 接口（打开 /docs）
streamlit run app.py           # RAG 的 Streamlit 网页
python agent.py                # AI Agent
python api_wrapper.py          # API 调用封装（重试+限流演示）
```

## 技术栈

DeepSeek · BGE-m3 · Chroma · FastAPI · Streamlit · OpenAI API · Python-dotenv

## 项目结构

```
├── rag_basic.py      # RAG 第一版（手写余弦相似度，教学版）
├── rag_v2.py         # RAG 第二版（多格式 + 重叠切分 + Chroma）
├── api.py            # RAG 的 FastAPI 后端接口
├── app.py            # RAG 的 Streamlit 网页界面
├── agent.py          # AI Agent（Function Calling 调用工具）
├── api_wrapper.py    # API 调用封装（重试 + 限流 + 批量）
├── docs/             # 待检索的文档
└── knowledge.txt     # 示例知识库
```

## 许可证

MIT
