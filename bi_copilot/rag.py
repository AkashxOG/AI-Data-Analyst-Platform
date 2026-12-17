"""RAG (Retrieval-Augmented Generation) over dataset *knowledge*.

What goes in: metadata, column descriptions, data-quality notes, pre-computed
summaries and any business notes the user types in. What does NOT go in:
the job of calculating numbers -- that's done by the pandas tools. RAG
helps the AI understand the data ("what does `discount` mean?", "which
column is the region?"), the tools give exact answers.

Pipeline: build Documents -> split into chunks (RecursiveCharacterTextSplitter)
-> embed each chunk (Gemini embeddings, or a local fallback in demo mode)
-> store vectors in a FAISS index -> at question time, embed the query and
retrieve the most similar chunks.
"""
from __future__ import annotations

import uuid
from typing import Any, Iterable

import faiss
import numpy as np
import pandas as pd
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import HashingVectorizer

from .data_loader import is_text
from .profiler import DatasetProfile, quality_label
from .schema import ColumnRoles

ROLE_DESCRIPTIONS = {
    "revenue": "monetary sales value (used for revenue/sales KPIs)",
    "profit": "profit or margin amount",
    "quantity": "number of units",
    "date": "transaction date/time (used for trends and time series)",
    "product": "product / item identifier",
    "category": "product category / grouping",
    "region": "geographic dimension",
    "customer": "customer identifier (used for segmentation)",
}


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
class LocalHashingEmbeddings(Embeddings):
    """Offline embeddings for demo mode (no API key needed).

    Uses scikit-learn's HashingVectorizer on words and character n-grams. It
    captures word overlap, not deep meaning, so it's weaker than Gemini
    embeddings -- but it's deterministic, free and works without internet."""

    def __init__(self, n_features: int = 2048):
        self.n_features = n_features
        self._word = HashingVectorizer(n_features=n_features, analyzer="word", ngram_range=(1, 2),
                                       alternate_sign=False, norm=None, token_pattern=r"(?u)\b\w+\b")
        self._char = HashingVectorizer(n_features=n_features, analyzer="char_wb", ngram_range=(3, 4),
                                       alternate_sign=False, norm=None)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        texts = [t.replace("_", " ").lower() for t in texts]
        m = (self._word.transform(texts) * 2.0 + self._char.transform(texts)).toarray().astype("float32")
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        m = m / np.where(norms == 0, 1, norms)
        return m.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


def make_embeddings(api_key: str | None, model: str) -> tuple[Embeddings, str]:
    """Return (embeddings, label). Gemini when a key exists, else local."""
    if api_key:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model=model, api_key=api_key), f"Gemini ({model})"
    return LocalHashingEmbeddings(), "Local hashing (demo mode)"


# --------------------------------------------------------------------------- #
# Minimal FAISS vector store on LangChain's official VectorStore interface
# --------------------------------------------------------------------------- #
class FaissVectorStore(VectorStore):
    """A small FAISS-backed LangChain VectorStore.

    Vectors are L2-normalised and stored in an `IndexFlatIP` (inner product),
    which makes the score equal to cosine similarity (1 = identical)."""

    def __init__(self, embedding: Embeddings, dim: int | None = None):
        self._embedding = embedding
        self.index: faiss.Index | None = faiss.IndexFlatIP(dim) if dim else None
        self.docs: list[Document] = []

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    @staticmethod
    def _normalise(vectors: list[list[float]]) -> np.ndarray:
        arr = np.asarray(vectors, dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.where(norms == 0, 1, norms)

    def add_texts(self, texts: Iterable[str], metadatas: list[dict[str, Any]] | None = None, *,
                  ids: list[str] | None = None, **kwargs: Any) -> list[str]:
        texts = list(texts)
        if not texts:
            return []
        vecs = self._normalise(self._embedding.embed_documents(texts))
        if self.index is None:
            self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        ids = ids or [str(uuid.uuid4()) for _ in texts]
        metadatas = metadatas or [{} for _ in texts]
        for t, m, i in zip(texts, metadatas, ids):
            self.docs.append(Document(page_content=t, metadata=m, id=i))
        return ids

    def similarity_search_with_score(self, query: str, k: int = 4, **kwargs: Any) -> list[tuple[Document, float]]:
        if self.index is None or self.index.ntotal == 0:
            return []
        q = self._normalise([self._embedding.embed_query(query)])
        scores, idx = self.index.search(q, min(k, self.index.ntotal))
        return [(self.docs[i], float(s)) for s, i in zip(scores[0], idx[0]) if i != -1]

    def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> list[Document]:
        return [d for d, _ in self.similarity_search_with_score(query, k)]

    def _select_relevance_score_fn(self):
        return lambda score: (score + 1) / 2  # cosine [-1, 1] -> [0, 1]

    @classmethod
    def from_texts(cls, texts: list[str], embedding: Embeddings, metadatas: list[dict] | None = None, *,
                   ids: list[str] | None = None, **kwargs: Any) -> "FaissVectorStore":
        store = cls(embedding)
        store.add_texts(texts, metadatas, ids=ids)
        return store


# --------------------------------------------------------------------------- #
# Knowledge documents
# --------------------------------------------------------------------------- #
def _fmt(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:,.2f}"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return str(v)


def build_documents(df: pd.DataFrame, profile: DatasetProfile, roles: ColumnRoles, dataset_name: str,
                    business_notes: str = "") -> list[Document]:
    docs: list[Document] = []
    role_of = {v: k for k, v in roles.as_dict().items() if v}

    # 1) Overview / metadata
    lines = [f"Dataset '{dataset_name}' overview.", f"It has {profile.n_rows:,} rows and {profile.n_cols} columns.",
             f"Columns: {', '.join(map(str, df.columns))}."]
    if roles.date:
        lines.append(f"Date column '{roles.date}' covers {df[roles.date].min().date()} to {df[roles.date].max().date()}.")
    for role, col in roles.as_dict().items():
        if col:
            lines.append(f"The {role} column is '{col}' ({ROLE_DESCRIPTIONS[role]}).")
    docs.append(Document(page_content="\n".join(lines), metadata={"source": "metadata", "topic": "overview"}))

    # 2) One description per column
    for c in df.columns:
        s = df[c]
        parts = [f"Column '{c}'."]
        if c in role_of:
            parts.append(f"Detected business role: {role_of[c]} - {ROLE_DESCRIPTIONS[role_of[c]]}.")
        parts.append(f"Data type: {s.dtype}. Unique values: {s.nunique(dropna=True):,}. "
                     f"Missing values: {int(s.isna().sum()):,} ({100 * s.isna().mean():.1f}%).")
        if pd.api.types.is_numeric_dtype(s):
            d = s.describe()
            parts.append(f"Numeric summary: min {_fmt(d['min'])}, median {_fmt(s.median())}, mean {_fmt(d['mean'])}, "
                         f"max {_fmt(d['max'])}, standard deviation {_fmt(d['std'])}.")
        elif pd.api.types.is_datetime64_any_dtype(s):
            parts.append(f"Date range: {s.min()} to {s.max()}.")
        elif is_text(s):
            top = s.value_counts().head(8)
            parts.append("Most common values: " + ", ".join(f"{k} ({v:,})" for k, v in top.items()) + ".")
        docs.append(Document(page_content=" ".join(parts), metadata={"source": "column", "column": str(c)}))

    # 3) Data quality
    q = [f"Data quality score: {profile.quality_score}/100 ({quality_label(profile.quality_score)}).",
         f"Completeness {profile.quality_breakdown['completeness']}%, uniqueness {profile.quality_breakdown['uniqueness']}%, "
         f"consistency {profile.quality_breakdown['consistency']}%.",
         f"Total missing cells: {profile.missing_total:,}. Duplicate rows: {profile.duplicate_rows:,}."]
    q += profile.quality_issues[:20]
    docs.append(Document(page_content="\n".join(q), metadata={"source": "quality"}))

    # 4) Pre-computed summaries (context only - tools give exact numbers)
    if roles.revenue:
        for dim in [roles.product, roles.category, roles.region, "channel", "payment_method", "customer_segment"]:
            if dim and dim in df.columns:
                g = df.groupby(dim)[roles.revenue].sum().sort_values(ascending=False)
                txt = (f"Summary of {roles.revenue} by {dim}: " +
                       "; ".join(f"{k}: {_fmt(v)} ({100 * v / g.sum():.1f}%)" for k, v in g.head(12).items()) + ".")
                docs.append(Document(page_content=txt, metadata={"source": "summary", "dimension": dim}))
        if roles.date:
            m = df.dropna(subset=[roles.date]).set_index(roles.date)[roles.revenue].resample("MS").sum()
            txt = f"Monthly {roles.revenue} totals: " + "; ".join(f"{i.strftime('%Y-%m')}: {_fmt(v)}" for i, v in m.items()) + "."
            docs.append(Document(page_content=txt, metadata={"source": "summary", "dimension": "month"}))

    # 5) User business notes
    if business_notes.strip():
        docs.append(Document(page_content="Business notes provided by the user:\n" + business_notes.strip(),
                             metadata={"source": "user_notes"}))
    return docs


class DatasetKnowledgeBase:
    """Builds and queries the FAISS index for one dataset."""

    def __init__(self, documents: list[Document], embeddings: Embeddings, embeddings_label: str,
                 chunk_size: int = 700, chunk_overlap: int = 80):
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                                                  separators=["\n\n", "\n", "; ", ". ", " ", ""])
        self.chunks = splitter.split_documents(documents)
        self.embeddings_label = embeddings_label
        self.store = FaissVectorStore.from_documents(self.chunks, embeddings)

    def search(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        return self.store.similarity_search_with_score(query, k=k)

    def retrieve_text(self, query: str, k: int = 4) -> str:
        hits = self.search(query, k)
        if not hits:
            return "No relevant knowledge found."
        return "\n\n".join(f"[{d.metadata.get('source')} | similarity {score:.2f}]\n{d.page_content}" for d, score in hits)
