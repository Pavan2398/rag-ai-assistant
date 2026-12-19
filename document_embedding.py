
from pathlib import Path

from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def get_valid_page_number(metadata):
    """
    Extract and validate the original PDF page number
    from Unstructured's element metadata.
    """

    page_number = metadata.get("page_number")

    if page_number is None or isinstance(page_number, bool):
        return None

    try:
        page_number = int(page_number)
    except (TypeError, ValueError):
        return None

    # PDF page numbers are 1-based.
    if page_number < 1:
        return None

    return page_number


def create_document_chunk(text, document_title, source_name, page_numbers):

    valid_pages = sorted(page_numbers)

    return Document(
        page_content=(
            f"Paper Title: {document_title}\n"
            f"---\n"
            f"{text}"
        ),
        metadata={
            "title": document_title,
            "source": source_name,
            "page_numbers": valid_pages,
            "page_number": (
                valid_pages[0] if len(valid_pages) == 1 else None
            )
        }
    )


def process_document(file_path, source_name=None):

    # Use the original uploaded filename instead of the temporary path.
    if source_name is None:
        source_name = Path(file_path).name

    loader = UnstructuredPDFLoader(
        file_path,
        mode="elements",
        strategy="fast"
    )

    elements = loader.load()

    document_title = "Unknown Title"

    processed_chunks = []

    current_chunk_text = ""
    current_page_numbers = set()

    for el in elements:

        category = el.metadata.get("category", "")

        page_number = get_valid_page_number(el.metadata)

        # Capture the main document title.
        if category == "Title" and document_title == "Unknown Title":
            document_title = el.page_content.strip()

        # When a new section heading appears,
        # save the previous semantic chunk.
        if category == "Title" and current_chunk_text.strip():

            new_doc = create_document_chunk(
                current_chunk_text,
                document_title,
                source_name,
                current_page_numbers
            )

            processed_chunks.append(new_doc)

            # Start a new semantic chunk.
            current_chunk_text = el.page_content + "\n"

            current_page_numbers = set()

            if page_number is not None:
                current_page_numbers.add(page_number)

        else:

            current_chunk_text += el.page_content + " "

            if page_number is not None:
                current_page_numbers.add(page_number)

    # Save the final semantic chunk.
    if current_chunk_text.strip():

        new_doc = create_document_chunk(
            current_chunk_text,
            document_title,
            source_name,
            current_page_numbers
        )

        processed_chunks.append(new_doc)

    # Fallback length limiter.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=250
    )

    final_chunks = text_splitter.split_documents(processed_chunks)

    # Assign a unique identifier to each final chunk.
    for index, chunk in enumerate(final_chunks, start=1):

        chunk.metadata["chunk_id"] = (
            f"{Path(source_name).name}#chunk-{index}"
        )

    return final_chunks
