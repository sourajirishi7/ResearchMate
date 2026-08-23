import os
from typing import List, Dict
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_pdf(path: str) -> List[Document]:
    reader = PdfReader(path)
    docs = []
    filename = os.path.basename(path)

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page": page_number,
                    },
                )
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)

def load_pdfs(paths: List[str]) -> List[Document]:
    all_docs = []
    for path in paths:
        all_docs.extend(load_pdf(path))
    return all_docs
