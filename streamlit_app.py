

import streamlit as st
import chromadb
import fitz
import re
import tempfile

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)

from rank_bm25 import BM25Okapi
from transformers import pipeline


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Research Paper Answer Bot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Research Paper Answer Bot")
st.markdown(
    "Ask questions from Generative AI research papers using RAG"
)


# ==========================================================
# LOAD MODELS
# ==========================================================

@st.cache_resource
def load_models():

    embedding_model = SentenceTransformer(
        "BAAI/bge-base-en-v1.5"
    )

    reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    generator = pipeline(
        "text-generation",
        model="microsoft/Phi-3-mini-4k-instruct",
        device_map="auto"
    )

    return (
        embedding_model,
        reranker,
        generator
    )


embedding_model, reranker, generator = load_models()


# ==========================================================
# DOCUMENT PROCESSING
# ==========================================================

def extract_text(pdf_file):

    pdf = fitz.open(
        stream=pdf_file.read(),
        filetype="pdf"
    )

    text = ""

    for page in pdf:
        text += page.get_text()

    return text


def chunk_document(
        text,
        chunk_size=500,
        overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(
            text[start:end]
        )

        start += chunk_size - overlap

    return chunks


def clean_chunk(text):

    text = text.replace("<EOS>", "")
    text = text.replace("<pad>", "")

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ==========================================================
# BUILD VECTOR DB
# ==========================================================

@st.cache_resource
def create_client():

    return chromadb.PersistentClient(
        path="./research_paper_db"
    )


client = create_client()


def build_vector_store(
        chunks,
        source_name):

    try:
        client.delete_collection(
            "papers"
        )
    except:
        pass

    collection = client.create_collection(
        "papers"
    )

    embeddings = embedding_model.encode(
        chunks,
        show_progress_bar=True
    )

    for idx, (chunk, emb) in enumerate(
            zip(chunks, embeddings)
    ):

        collection.add(
            ids=[str(idx)],
            documents=[chunk],
            metadatas=[
                {"source": source_name}
            ],
            embeddings=[
                emb.tolist()
            ]
        )

    return collection


# ==========================================================
# RETRIEVAL
# ==========================================================

def dense_retrieve(
        collection,
        query,
        top_k=5):

    q_emb = embedding_model.encode(
        query
    ).tolist()

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k
    )

    return results


def create_bm25(chunks):

    tokenized = [
        c.split()
        for c in chunks
    ]

    return BM25Okapi(
        tokenized
    )


def bm25_retrieve(
        bm25,
        chunks,
        query,
        top_k=5):

    scores = bm25.get_scores(
        query.split()
    )

    ranked = sorted(
        enumerate(scores),
        key=lambda x: x[1],
        reverse=True
    )

    docs = []

    for idx, _ in ranked[:top_k]:
        docs.append(
            chunks[idx]
        )

    return docs


def rerank_docs(
        query,
        docs):

    pairs = [
        (query, doc)
        for doc in docs
    ]

    scores = reranker.predict(
        pairs
    )

    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        d[0]
        for d in ranked
    ]


def hybrid_search(
        collection,
        bm25,
        chunks,
        query):

    dense = dense_retrieve(
        collection,
        query,
        top_k=3
    )

    dense_docs = dense["documents"][0]

    sparse_docs = bm25_retrieve(
        bm25,
        chunks,
        query,
        top_k=3
    )

    docs = dense_docs + sparse_docs

    unique_docs = []

    seen = set()

    for d in docs:

        d = clean_chunk(d)

        if d not in seen:

            unique_docs.append(d)
            seen.add(d)

    ranked = rerank_docs(
        query,
        unique_docs
    )

    return ranked[:3]


# ==========================================================
# GENERATE ANSWER
# ==========================================================

def generate_answer(
        question,
        context):

    prompt = f"""
You are an expert research assistant.

Use only the provided context.

Context:
{context}

Question:
{question}

Answer:
"""

    response = generator(
        prompt,
        max_new_tokens=200,
        do_sample=False,
        return_full_text=False
    )

    return response[0]["generated_text"]


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.header("Upload Papers")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF Research Papers",
    type=["pdf"],
    accept_multiple_files=True
)


# ==========================================================
# INDEX PAPERS
# ==========================================================

if uploaded_files:

    all_chunks = []

    sources = []

    with st.spinner(
            "Processing Papers..."
    ):

        for pdf in uploaded_files:

            text = extract_text(pdf)

            chunks = chunk_document(
                text
            )

            all_chunks.extend(
                chunks
            )

            sources.append(
                pdf.name
            )

        collection = build_vector_store(
            all_chunks,
            ",".join(sources)
        )

        bm25 = create_bm25(
            all_chunks
        )

    st.success(
        f"{len(uploaded_files)} papers indexed successfully."
    )

    # ======================================================
    # CHAT
    # ======================================================

    question = st.text_input(
        "Ask a question"
    )

    if question:

        with st.spinner(
                "Generating answer..."
        ):

            docs = hybrid_search(
                collection,
                bm25,
                all_chunks,
                question
            )

            context = "\n\n".join(
                docs
            )

            answer = generate_answer(
                question,
                context
            )

        st.subheader("Answer")

        st.write(answer)

        st.subheader(
            "Top Retrieved Context"
        )

        for i, doc in enumerate(
                docs,
                1
        ):

            with st.expander(
                    f"Context {i}"
            ):

                st.write(
                    doc[:1000]
                )

else:

    st.info(
        "Upload one or more research papers to begin."
    )
