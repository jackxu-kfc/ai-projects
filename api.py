"""RAG 后端服务：把 RAG 项目包成 FastAPI 接口

运行：
    uvicorn api:app --reload
然后浏览器打开 http://127.0.0.1:8000/docs 即可可视化测试接口。

小技巧：先设好 key 再运行，避免手动输入：
    PowerShell:  $env:LLM_API_KEY="..." ; $env:EMB_API_KEY="..."
    Git Bash:    export LLM_API_KEY="..." ; export EMB_API_KEY="..."
"""
import os
from fastapi import FastAPI
from pydantic import BaseModel

import rag_v2  # 复用 RAG 核心逻辑（load_docs / split / embed / build_index / answer）

app = FastAPI(title="RAG 知识库问答 API")

# ---- 启动时：加载 docs/ 文件夹里的文档，建向量库 ----
DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
_chunks = []
for text in rag_v2.load_docs(DOCS):
    _chunks.extend(rag_v2.split_with_overlap(text))

if _chunks:
    col = rag_v2.build_index(_chunks)
    print(f"✅ 向量库已就绪，共 {len(_chunks)} 块")
else:
    col = None
    print("⚠️ docs/ 文件夹里没有文档，请先放入文件再重启服务")


class AskRequest(BaseModel):
    """请求体格式：{"question": "你的问题"}"""
    question: str


@app.get("/")
def root():
    return {"status": "ok", "message": "RAG 知识库问答服务运行中"}


@app.post("/ask")
def ask(req: AskRequest):
    if col is None:
        return {"error": "向量库未构建，请先在 docs/ 文件夹放入文档并重启服务"}

    answer, hits = rag_v2.answer(req.question, col)
    # hits 是 [(原文, 距离), ...]，整理成可读的 JSON
    sources = [{"text": doc, "distance": round(d, 3)} for doc, d in hits]
    return {"answer": answer, "sources": sources}
