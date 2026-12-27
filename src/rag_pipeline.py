from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from src.prompt_loader import load_prompt_config
from src.retriever import HybridRerankRetriever

load_dotenv()


class RAGResponse(BaseModel):
    can_answer: bool = Field(
        description="True ONLY if the Context explicitly supports answering the question."
    )
    answer: str = Field(
        description="Grounded answer with inline citations like [source, p.page]."
    )
    citations: list[str] = Field(
        description="Exact citation tags used, without brackets, e.g. ['wsn.pdf, p.3']."
    )


def make_tag(doc: Document) -> str:
    source = doc.metadata.get("source", "unknown")
    page = doc.metadata.get("page", "?")
    return f"{source}, p.{page}"


class RAGPipeline:
    def __init__(self, prompt_version: str = "v1") -> None:
        self.config = load_prompt_config(prompt_version)
        self.retriever = HybridRerankRetriever()

        llm = ChatGoogleGenerativeAI(
            model=self.config["model"],
            temperature=self.config["temperature"],
        )
        self.structured_llm = llm.with_structured_output(RAGResponse)

        self.prompt = ChatPromptTemplate(
            [
                ("system", self.config["system_prompt"]),
                ("human", self.config["human_template"]),
            ]
        )

    def _format_context(self, docs: list[Document]) -> str:
        blocks = [f"[{make_tag(doc)}]\n{doc.page_content}" for doc in docs]
        return "\n\n---\n\n".join(blocks)

    def ask(self, question: str) -> dict:
        scored_docs = self.retriever.retrieve(
            query=question,
            candidate_k=self.config["candidate_k"],
            final_k=self.config["final_k"],
        )

        # Layer 1 Guardrail: Drop chunks below the reranker confidence threshold
        min_score = self.config["min_rerank_score"]
        qualified = [(doc, score) for doc, score in scored_docs if score >= min_score]

        if not qualified:
            return {
                "question": question,
                "answer": self.config["abstention_message"],
                "citations": [],
                "abstained": True,
                "abstention_reason": "No retrieved chunks met the confidence threshold.",
                "contexts": [],
                "retrieved": scored_docs,
                "prompt_version": self.config["version"],
            }

        docs = [doc for doc, _ in qualified]
        valid_tags = {make_tag(doc) for doc in docs}
        context = self._format_context(docs)

        messages = self.prompt.invoke({"context": context, "question": question})
        result: RAGResponse = self.structured_llm.invoke(messages)

        # Layer 2 Guardrail: Verify every citation actually exists in retrieved chunks
        verified_citations = []
        for raw_tag in result.citations:
            cleaned = raw_tag.strip().strip("[]").strip()
            if cleaned in valid_tags and cleaned not in verified_citations:
                verified_citations.append(cleaned)

        if not result.can_answer or not verified_citations:
            return {
                "question": question,
                "answer": self.config["abstention_message"],
                "citations": [],
                "abstained": True,
                "abstention_reason": "Retrieved context did not support a cited answer.",
                "contexts": [doc.page_content for doc in docs],
                "retrieved": qualified,
                "prompt_version": self.config["version"],
            }

        return {
            "question": question,
            "answer": result.answer,
            "citations": verified_citations,
            "abstained": False,
            "abstention_reason": None,
            "contexts": [doc.page_content for doc in docs],
            "retrieved": qualified,
            "prompt_version": self.config["version"],
        }