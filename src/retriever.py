import re
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import torch

load_dotenv()

CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "ask_my_docs"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def doc_key(doc: Document) -> tuple:
    return (
        doc.metadata.get("source", ""),
        doc.metadata.get("page", 0),
        doc.metadata.get("chunk_id", doc.page_content[:80]),
    )


class HybridRerankRetriever:
    def __init__(self) -> None:
        embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
        self.vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(CHROMA_DIR),
        )

        raw = self.vector_store.get(include=["documents", "metadatas"])
        self.all_docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(raw["documents"], raw["metadatas"])
        ]

        if not self.all_docs:
            raise ValueError("ChromaDB is empty. Run 'python src/ingest.py' first.")

        tokenized_corpus = [tokenize(doc.page_content) for doc in self.all_docs]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self.reranker = CrossEncoder(
            RERANKER_MODEL,
            activation_fn=torch.nn.Sigmoid(),
        )

    def _bm25_search(self, query: str, k: int) -> list[Document]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )
        return [self.all_docs[i] for i in ranked_indices if scores[i] > 0][:k]

    def _rrf_merge(
        self,
        vector_docs: list[Document],
        bm25_docs: list[Document],
        rrf_k: int = 60,
    ) -> list[Document]:
        rrf_scores: dict[tuple, float] = {}
        doc_map: dict[tuple, Document] = {}

        for results in (vector_docs, bm25_docs):
            for rank, doc in enumerate(results, start=1):
                key = doc_key(doc)
                doc_map[key] = doc
                rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (rrf_k + rank))

        sorted_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)
        return [doc_map[k] for k in sorted_keys]

    def retrieve(
        self,
        query: str,
        candidate_k: int = 10,
        final_k: int = 3,
    ) -> list[tuple[Document, float]]:
        safe_k = min(candidate_k, len(self.all_docs))

        vector_docs = self.vector_store.similarity_search(query, k=safe_k)
        bm25_docs = self._bm25_search(query, k=safe_k)
        candidates = self._rrf_merge(vector_docs, bm25_docs)

        if not candidates:
            return []

        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.reranker.predict(pairs)

        scored_docs = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [(doc, float(score)) for doc, score in scored_docs[:final_k]]


if __name__ == "__main__":
    retriever = HybridRerankRetriever()
    test_queries = [
        "What command should I run if ERR_504_GATEWAY spikes?",
        "What are the typical hardware specifications of a sensor node?",
        "What is the company dress code?",
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        results = retriever.retrieve(q, candidate_k=10, final_k=3)
        for rank, (doc, score) in enumerate(results, start=1):
            src = doc.metadata.get("source")
            page = doc.metadata.get("page")
            cid = doc.metadata.get("chunk_id")
            print(f"  {rank}. [score={score:.4f}] {src} (Page {page}, Chunk {cid})")