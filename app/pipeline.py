import io
import os
from ntpath import join
from pathlib import Path
from xml.parsers.expat import model
from pypdf import PdfReader 
from app.recursive_chunker import recursive_split_text 
from app.embedding_generator import generate_embeddings 
from app.vector_store import replace_document 
from app.retriever import hybrid_search
from app.llm import generate_answer



#1. Document Text Extraction

def extract_text(name,data):
    ext = Path(name).suffix.lower()
    if ext == ".txt":
        return data.decode("utf-8", errors="replace")
    elif ext == ".pdf":
        pdf = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in pdf.pages)
    elif ext == ".docx":
        try:
            from docx import Document
            document = Document(io.BytesIO(data))
            extracted_text = "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )
            return extracted_text
        except (ImportError, OSError) as exc:
            raise ValueError(
                "python-docx could not be loaded (Windows may have blocked it). "
                "Please upload a TXT or PDF instead."
            ) from exc
    else:
        raise ValueError(
            "Unsupported file format. Please upload a TXT, PDF, or DOCX file."
        )

#2. Document Ingestion PIPELINE

def ingest(name, data):
    text = extract_text(name, data)
    if not text.strip():
        raise ValueError("no readable text found in the uploaded document")
    chunks = recursive_split_text(text)
    if not chunks:
        raise ValueError("no text chunks could be generated from the document")
    vectors = generate_embeddings(chunks)
    replace_document(name, chunks, vectors)
    return len(chunks)

#3. RAG QA PIPELINE

def ask(question,provider, top_k=4,model='llama3.2:3b'):
    results = hybrid_search(question,top_k)
    if not results:
        return (
            'I could not find relabvent information',
            'in the uploded document'
        ), results

#4 - Prepare context for the llm

    context = "\n\n".join(
        f"Source: {result['source']}\n"
        f"Content: {result['content']}"
        for result in results
    )

# Generate answer using the LLM
    answer = generate_answer(
        question, 
        context,
        provider=provider,
        model=model)
    return answer, results


# # Runs only with: python -m app.pipeline
# if __name__ == "__main__":
#     from app.vector_store import DB

#     sample = Path(__file__).resolve().parent.parent / "data" / "raw" / "company_hr_policy.txt"
#     count = ingest(sample.name, sample.read_bytes())
#     print(f"Stored {count} chunks from {sample.name} in {DB}")

#     while True:
#         try:
#             question = input("\nQuestion (press Enter to quit): ").strip()
#         except EOFError:
#             break
#         if not question:
#             break
#         answer, _ = ask(question, "ollama")
#         print(answer)

