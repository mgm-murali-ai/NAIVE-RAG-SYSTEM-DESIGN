"""Split document text into overlapping chunks."""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def recursive_split_text(text, chunk_size=700, chunk_overlap=200):
    """Split on paragraphs first, then lines, sentences and words."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    # return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]
    return splitter.split_text(text) if text.strip() else []
