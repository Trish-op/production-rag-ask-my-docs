import shutil
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DATA_DIR = Path("data")
CHROMA_DIR = Path("chroma_db")


def load_documents(data_dir: Path) -> list[Document]:
    documents = []

    for file_path in data_dir.iterdir():
        if file_path.suffix.lower() == ".pdf":
            reader = PdfReader(file_path)
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={"source": file_path.name, "page": page_num},
                        )
                    )
        elif file_path.suffix.lower() in {".md", ".txt"}:
            text = file_path.read_text(encoding="utf-8")
            if text.strip():
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": file_path.name, "page": 1},
                    )
                )

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=600,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(documents)

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx

    return chunks


def build_vector_store(chunks: list[Document]) -> None:
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name="ask_my_docs",
    )


def main() -> None:
    docs = load_documents(DATA_DIR)
    if not docs:
        print("No .pdf, .md, or .txt files found in the data/ folder.")
        return

    print(f"Loaded {len(docs)} document page(s).")

    chunks = split_documents(docs)
    print(f"Split into {len(chunks)} chunk(s).")

    build_vector_store(chunks)
    print(f"Stored embeddings in '{CHROMA_DIR}/' successfully.")


if __name__ == "__main__":
    main()