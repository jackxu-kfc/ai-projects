"""项目1 · RAG v2：真实文档解析 + 重叠切分 + Chroma 向量库

相比 v1（rag_basic.py）的升级：
  1. 支持 txt / md / pdf / docx 多种文档（把文件丢进 docs/ 文件夹即可）
  2. 重叠切分（滑动窗口），减少把相关内容切开的问题
  3. 用 Chroma 向量数据库存储和检索（生产级做法，面试会问）
"""
import os
import glob
import getpass

from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv()  # 从 .env 文件加载密钥，就不用每次手动输入了


def _get_key(env_name, prompt):
    key = os.getenv(env_name)
    if not key:
        key = getpass.getpass(prompt)
    key = key.strip()
    if not key.isascii():
        raise SystemExit(f"⚠️ {env_name} 含非英文字符，请重新复制。")
    return key


# ---- 配置 ----
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
LLM_KEY = _get_key("LLM_API_KEY", "请输入 DeepSeek API Key: ")

EMB_BASE_URL = os.getenv("EMB_BASE_URL", "https://api.siliconflow.cn/v1")
EMB_MODEL = os.getenv("EMB_MODEL", "BAAI/bge-m3")
EMB_KEY = _get_key("EMB_API_KEY", "请输入硅基流动 API Key: ")

llm = OpenAI(api_key=LLM_KEY, base_url=LLM_BASE_URL)
emb = OpenAI(api_key=EMB_KEY, base_url=EMB_BASE_URL)


def embed_texts(texts, batch=32):
    """分批向量化，避免一次请求太多文本超限。"""
    out = []
    for i in range(0, len(texts), batch):
        resp = emb.embeddings.create(model=EMB_MODEL, input=texts[i:i + batch])
        out.extend(d.embedding for d in resp.data)
    return out


# ---- 1. 文档加载 ----
def load_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".txt", ".md"):
        with open(path, encoding="utf-8") as f:
            return f.read()
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(path)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if ext == ".docx":
        from docx import Document
        doc = Document(path)
        parts = [p.text for p in doc.paragraphs]
        # 表格里的文字也要提取（简历表头常在表格里，很容易漏）
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    parts.append(cell.text)
        return "\n".join(parts)
    raise ValueError(f"不支持的格式：{ext}")


def load_docs(folder):
    texts = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        if os.path.splitext(path)[1].lower() in (".txt", ".md", ".pdf", ".docx"):
            try:
                texts.append(load_file(path))
                print(f"  已加载：{os.path.basename(path)}")
            except Exception as e:
                print(f"  跳过 {os.path.basename(path)}：{e}")
    return texts


# ---- 2. 重叠切分 ----
def split_with_overlap(text, chunk_size=300, overlap=50):
    text = text.replace("\n", " ").strip()
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        if start + chunk_size >= len(text):
            break
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


# ---- 3. Chroma 向量库 ----
def build_index(chunks, db_dir="./chroma_db"):
    client = chromadb.PersistentClient(path=db_dir)
    # 每次重建（demo 简单做法；正式项目要按文档 ID 做增量更新）
    try:
        client.delete_collection("my_docs")
    except Exception:
        pass
    # cosine 空间：返回的距离越小越相似
    col = client.create_collection("my_docs", metadata={"hnsw:space": "cosine"})
    ids = [str(i) for i in range(len(chunks))]
    vecs = embed_texts(chunks)
    col.add(ids=ids, embeddings=vecs, documents=chunks)
    return col


def retrieve(col, question, k=3):
    qv = embed_texts([question])[0]
    res = col.query(query_embeddings=[qv], n_results=k)
    docs = res["documents"][0]
    dists = res["distances"][0]  # cosine 距离，越小越相似
    return list(zip(docs, dists))


# ---- 4. 生成 ----
def answer(question, col):
    hits = retrieve(col, question)
    context = "\n\n".join(f"【资料{i+1}】{doc}" for i, (doc, _) in enumerate(hits))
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
    DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
    chunks = []
    for text in load_docs(DOCS):
        chunks.extend(split_with_overlap(text))
    print(f"共切成 {len(chunks)} 块，正在建向量库...")
    col = build_index(chunks)
    print("向量库建好了，开始提问（输入 exit 退出）。\n")
    while True:
        q = input("你问: ").strip()
        if q.lower() in ("exit", "quit", "q"):
            print("再见！")
            break
        if not q:
            continue
        ans, hits = answer(q, col)
        print(f"\n===== 回答 =====\n{ans}")
        print("\n===== 命中的资料 =====")
        for i, (doc, d) in enumerate(hits):
            print(f"[{i+1}] 距离 {d:.3f}: {doc[:60]}...")
        print()
