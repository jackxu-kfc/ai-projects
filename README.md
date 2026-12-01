# 大模型应用项目（RAG + Agent）

一个基于**检索增强生成（RAG）**的知识库问答系统，支持多格式文档上传，实现「文档解析 → 切块 → 向量检索 → 带引用生成」的完整流程。

## 功能特性

- 支持 txt / md / pdf / docx 多格式文档解析
- 重叠切分（overlap chunking），减少信息被切断
- 基于 BGE 模型的 Embedding 向量化
- 基于 Chroma 的向量存储与检索
- 「仅基于资料回答 + 无资料拒答」策略缓解大模型幻觉
- 三种使用方式：命令行 / FastAPI 接口 / Streamlit 网页

## 技术栈

| 模块 | 技术 |
|---|---|
| 生成 | DeepSeek |
| 向量化 | BGE-m3（硅基流动） |
| 向量数据库 | Chroma |
| 后端接口 | FastAPI |
| 网页界面 | Streamlit |
| 文档解析 | pypdf、python-docx |

## 架构

```
文档 → 解析 → 切块 → 向量化 → 存入 Chroma
                                ↓
问题 → 向量化 → 检索 top-k → 拼 prompt → DeepSeek 生成 → 带引用回答
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置密钥

复制 `.env.example` 为 `.env`，填入你的 API Key：

```
LLM_API_KEY=你的DeepSeek key
EMB_API_KEY=你的硅基流动 key
```

### 3. 运行（三种方式任选）

**命令行版：**

```bash
python rag_v2.py
```

**FastAPI 接口：**

```bash
uvicorn api:app --reload
# 打开 http://127.0.0.1:8000/docs 可视化测试
```

**Streamlit 网页版：**

```bash
streamlit run app.py
```

## 项目结构

```
project1-rag/
├── rag_basic.py      # 第一版：手写余弦相似度（教学版）
├── rag_v2.py         # 第二版：多格式 + 重叠切分 + Chroma
├── api.py            # FastAPI 后端接口
├── app.py            # Streamlit 网页界面
├── agent.py          # AI Agent（Function Calling 调用工具）
├── docs/             # 待检索的文档
└── knowledge.txt     # 示例知识库
```

## 许可证

MIT
