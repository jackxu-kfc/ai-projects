
"""项目1 · RAG 知识库问答系统（第一版：核心流程）

流程：知识库文档 → 切分 → Embedding 向量化 → 检索(余弦相似度) → 拼提示词 → 大模型回答

需要两个 API Key：
  1. DeepSeek（生成回答，你已有）
  2. 硅基流动 SiliconFlow（向量化 embedding，免费），见 README_RAG.md
"""
import math
import os
import getpass

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # 从 .env 文件加载密钥，就不用每次手动输入了


def _get_key(env_name, prompt):
    """读环境变量，没有就交互输入，并做基本清洗校验。"""
    key = os.getenv(env_name)
    if not key:
        key = getpass.getpass(prompt)
    key = key.strip()
    if not key.isascii():
        raise SystemExit(f"⚠️ {env_name} 含非英文字符，请重新复制。")
    return key


# ---- 配置区 ----
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
LLM_KEY = _get_key("LLM_API_KEY", "请输入 DeepSeek API Key: ")

EMB_BASE_URL = os.getenv("EMB_BASE_URL", "https://api.siliconflow.cn/v1")
EMB_MODEL = os.getenv("EMB_MODEL", "BAAI/bge-m3")
EMB_KEY = _get_key("EMB_API_KEY", "请输入硅基流动 API Key: ")

llm = OpenAI(api_key=LLM_KEY, base_url=LLM_BASE_URL)
emb = OpenAI(api_key=EMB_KEY, base_url=EMB_BASE_URL)


# ---- 1. 加载知识库 + 切分 ----
def load_and_split(path, chunk_size=200):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    # 按句号切分，再按 chunk_size 字归并成块
    sentences = text.replace("\n", " ").split("。")
    chunks, cur = [], ""
    for s in sentences:
        if len(cur) + len(s) > chunk_size and cur:
            chunks.append(cur.strip())
            cur = s + "。"
        else:
            cur += s + "。"
    if cur.strip():
        chunks.append(cur.strip())
    return [c for c in chunks if c]


# ---- 2. 向量化 ----
def embed_texts(texts):
    resp = emb.embeddings.create(model=EMB_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def cosine(a, b):
    """余弦相似度：值越接近 1 表示两个向量越相似。"""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb + 1e-9)


# ---- 3. 检索 ----
def retrieve(question, chunk_vecs, chunks, k=3):
    qv = embed_texts([question])[0]
    scored = sorted(
        ((cosine(qv, v), c) for c, v in zip(chunks, chunk_vecs)),
        key=lambda t: t[0],
        reverse=True,
    )[:k]
    return scored


# ---- 4. 生成 ----
def answer(question, chunk_vecs, chunks):
    hits = retrieve(question, chunk_vecs, chunks)
    context = "\n\n".join(f"【资料{i+1}】{c}" for i, (_, c) in enumerate(hits))
    prompt = (
        "你是知识库助手。请只根据下面资料回答问题；资料里没有就说不知道，不要编造。\n\n"
        f"资料：\n{context}\n\n"
        f"问题：{question}\n\n回答："
    )
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return resp.choices[0].message.content, hits


if __name__ == "__main__":
    KB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge.txt")
    chunks = load_and_split(KB)
    print(f"知识库已加载，切成 {len(chunks)} 块，正在向量化...")
    chunk_vecs = embed_texts(chunks)
    print("向量化完成。开始提问吧（输入 exit 退出）。\n")
    while True:
        q = input("你问: ").strip()
        if q.lower() in ("exit", "quit", "q"):
            print("再见！")
            break
        if not q:
            continue
        ans, hits = answer(q, chunk_vecs, chunks)
        print(f"\n===== 回答 =====\n{ans}")
        print("\n===== 命中的资料 =====")
        for i, (s, c) in enumerate(hits):
            print(f"[{i+1}] 相似度 {s:.3f}: {c[:50]}...")
        print()
