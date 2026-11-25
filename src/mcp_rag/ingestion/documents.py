"""Convert loaded PDF pages into LlamaIndex Documents."""

from llama_index.core import Document


def pages_to_documents(pages: list[dict]) -> list[Document]:
    """Turn load_pdf() output into one LlamaIndex Document per page.

    - Metadata keeps `source` and `page`, so every chunk made from this
      Document can later point back to "file.pdf, page 3".
    - The ID is deterministic ("file.pdf#page=3"), so re-loading the same
      PDF gives the same IDs instead of random ones (this avoids duplicates
      once we store them in Qdrant).
    - Pages with no text (blank or scanned) are skipped: there is nothing
      to embed. OCR is a later milestone.
    """
    documents = []
    for page in pages:
        if not page["text"].strip():
            continue
        documents.append(
            Document(
                id_=f"{page['source']}#page={page['page']}",
                text=page["text"],
                metadata={"source": page["source"], "page": page["page"]},
            )
        )
    return documents
