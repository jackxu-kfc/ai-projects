"""RAG 知识库问答系统 · Streamlit 网页界面

运行：
    streamlit run app.py
"""
import os
import tempfile

import streamlit as st
from openai import OpenAI
import chromadb

st.set_page_config(page_title="RAG 知识库问答", layout="wide")
st.title("📚 RAG 知识库问答系统")

# ================= 侧边栏：API 配置 =================
with st.sidebar:
    st.header("⚙️ API 配置")
    llm_key = st.text_input("DeepSeek API Key", type="password",
                            value=os.getenv("DEEPSEEK_API_KEY", ""))
    emb_key = st.text_input("硅基流动 API Key", type="password",
                            value=os.getenv("SILICONFLOW_API_KEY", ""))
    emb_model = st.text_input("Embedding 模型", value="BAAI/bge-m3")
    chunk_size = st.slider("切分大小（字）", 100, 800, 300, step=50)
    k = st.slider("检索条数 k", 1, 10, 3)


# ================= 核心函数 =================
def get_clients():
    if not llm_key or not emb_key:
        st.error("请先在左侧填好两个 API Key")
        st.stop()
    llm = OpenAI(api_key=llm_key.strip(), base_url="https://api.deepseek.com")
    emb = OpenAI(api_key=emb_key.strip(), base_url="https://api.siliconflow.cn/v1")
    return llm, emb


def embed_texts(emb, texts, model):
    out = []
    for i in range(0, len(texts), 32):
        resp = emb.embeddings.create(model=model, input=texts[i:i + 32])
        out.extend(d.embedding for d in resp.data)
    return out


def load_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".txt", ".md"):
        with open(path, encoding="utf-8") as f:
            return f.read()
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    if ext == ".docx":
        from docx import Document
        doc = Document(path)
        parts = [p.text for p in doc.paragraphs]
        # 表格里的文字也要提取
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    parts.append(cell.text)
        return "\n".join(parts)
    return ""


def split_with_overlap(text, chunk_size, overlap=50):
    text = text.replace("\n", " ").strip()
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        if start + chunk_size >= len(text):
            break
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


# ================= 状态 =================
if "col" not in st.session_state:
    st.session_state.col = None

# ================= 第 1 步：上传文档 & 建库 =================
st.header("① 上传文档，构建知识库")
uploaded = st.file_uploader("支持 txt / md / pdf / docx，可多选",
                            type=["txt", "md", "pdf", "docx"],
                            accept_multiple_files=True)

if uploaded and st.button("构建知识库", type="primary"):
    llm, emb = get_clients()
    texts = []
    for f in uploaded:
        # 上传的是字节流，先落到临时文件再解析（pypdf/docx 需要文件路径）
        suffix = os.path.splitext(f.name)[1]
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(f.read())
            tmp_path = tmp.name
        texts.append(load_file(tmp_path))
        os.unlink(tmp_path)

    chunks = []
    for t in texts:
        chunks.extend(split_with_overlap(t, chunk_size))

    if not chunks:
        st.error("没有提取到文本，请检查文件。")
    else:
        with st.spinner("正在向量化并构建索引..."):
            client = chromadb.PersistentClient(path="./chroma_db")
            try:
                client.delete_collection("my_docs")
            except Exception:
                pass
            col = client.create_collection("my_docs", metadata={"hnsw:space": "cosine"})
            vecs = embed_texts(emb, chunks, emb_model)
            col.add(ids=[str(i) for i in range(len(chunks))],
                    embeddings=vecs, documents=chunks)
            st.session_state.col = col
        st.success(f"✅ 知识库构建完成，共 {len(chunks)} 块。")

# ================= 第 2 步：提问 =================
st.header("② 提问")
question = st.text_input("输入你的问题")

if question and st.session_state.col is not None:
    llm, emb = get_clients()
    col = st.session_state.col

    qv = embed_texts(emb, [question], emb_model)[0]
    res = col.query(query_embeddings=[qv], n_results=k)
    docs = res["documents"][0]
    dists = res["distances"][0]

    context = "\n\n".join(f"【资料{i+1}】{d}" for i, d in enumerate(docs))
    prompt = (
        "你是知识库助手。请只根据下面资料回答问题；资料里没有就说不知道，不要编造。\n\n"
        f"资料：\n{context}\n\n"
        f"问题：{question}\n\n回答："
    )
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    answer = resp.choices[0].message.content

    st.subheader("💬 回答")
    st.write(answer)
    st.subheader("📑 命中的资料")
    for i, (d, dist) in enumerate(zip(docs, dists)):
        st.write(f"**[{i+1}] 距离 {dist:.3f}**")
        st.info(d)
