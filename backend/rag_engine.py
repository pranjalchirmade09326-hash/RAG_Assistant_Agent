from pathlib import Path
from typing import List, Tuple
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = str(Path(__file__).parent / "chroma_db")
UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


def get_vectorstore() -> Chroma:
    embeddings = OpenAIEmbeddings()
    return Chroma(
        collection_name="knowledge_base",
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def ingest_file(file_path: Path, filename: str) -> int:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif suffix in [".txt", ".md"]:
        loader = TextLoader(str(file_path), encoding="utf-8")
    else:
        raise ValueError("Only .pdf, .txt, and .md files are supported.")

    docs = loader.load()
    for d in docs:
        d.metadata["source"] = filename

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(docs)

    if not chunks:
        return 0

    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    return len(chunks)


def retrieve_context(query: str, k: int = 4) -> Tuple[str, List[str]]:
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search(query, k=k)
    if not results:
        return "No relevant documents found in the knowledge base.", []

    formatted = []
    sources = set()
    for i, doc in enumerate(results, 1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "")
        page_label = f" (p.{page + 1})" if isinstance(page, int) else ""
        sources.add(f"{src}{page_label}")
        formatted.append(f"[{i}] Source: {src}{page_label}\n{doc.page_content}")

    return "\n\n".join(formatted), sorted(list(sources))
