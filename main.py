import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import tempfile
from document_embedding import process_document
from vector_storage import (
    create_vector_store,
    load_vector_store
)
from rag_backend import setup_rag_chain

print("Initializing Streamlit app....")

st.set_page_config(page_title="RAG Research Assistant", layout="wide")
st.title("📄 AI Research Assistant")
st.markdown("""
Upload a PDF document, and ask questions about its content. The AI will retrieve relevant sections and provide answers based on the document's information.
""")

# Initialize session state for the RAG chain
if "rag_chain" not in st.session_state:

    st.session_state.rag_chain = None

    # Attempt to load an existing FAISS index
    try:
        vector_store = load_vector_store()

        if vector_store is not None:

            st.session_state.rag_chain = setup_rag_chain(
                vector_store
            )

            st.success(
                "Previously indexed documents restored successfully!"
            )

        else:
            st.info(
                "No saved FAISS index found. "
                "Upload a PDF to get started."
            )

    except Exception as e:

        st.error(f"Could not load saved FAISS index: {e}")

# Sidebar for file upload
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF to analyze", type=["pdf"])
    
    if uploaded_file and st.button("Process Document"):
        with st.spinner("Processing and Embedding..."):
            # Save uploaded file temporarily to pass to PyPDFLoader
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            # Execute the pipeline
            # chunks = process_document(tmp_path)
            chunks = process_document(tmp_path,source_name=uploaded_file.name)
            vector_store = create_vector_store(chunks)
            st.session_state.rag_chain = setup_rag_chain(vector_store)
            
            os.remove(tmp_path) # Cleanup
            st.success("Document successfully processed!")


# Main chat interface
user_query = st.text_input("Ask a question about the document:")

if user_query:
    if st.session_state.rag_chain is None:
        st.warning("Please upload and process a pdf document first.")
    else:
        with st.spinner("Searching for answers..."):
            response = st.session_state.rag_chain.invoke({"input": user_query})

        st.markdown("### Answer:")
        st.write(response["answer"])

        # Display the retrieved source context
        with st.expander("View Source Context"):

            retrieved_documents = response["context"]

            # Store unique source-page combinations.
            citations = []
            seen_citations = set()

            for i, doc in enumerate(retrieved_documents):

                metadata = doc.metadata

                source_name = metadata.get(
                    "title",
                    metadata.get("source", "Unknown Source")
                )

                page_numbers = metadata.get("page_numbers", [])

                # Backward compatibility with chunks containing
                # only a single page_number.
                if not page_numbers:
                    page_number = metadata.get("page_number")

                    if page_number is not None:
                        page_numbers = [page_number]

                st.markdown(f"### Retrieved Chunk {i + 1}")

                chunk_id = metadata.get("chunk_id", "Not available")
                st.caption(f"Chunk ID: {chunk_id}")

                st.write(doc.page_content)

                if page_numbers:

                    valid_pages = sorted({
                        page for page in page_numbers
                        if isinstance(page, int)
                        and not isinstance(page, bool)
                        and page >= 1
                    })

                    if valid_pages:
                        for page in valid_pages:
                            citation_key = (source_name, page)

                            if citation_key not in seen_citations:
                                seen_citations.add(citation_key)
                                citations.append(
                                    f"{source_name} — Page {page}"
                                )

                else:
                    citation_key = (source_name, None)

                    if citation_key not in seen_citations:
                        seen_citations.add(citation_key)
                        citations.append(
                            f"{source_name} — Page unavailable"
                        )

            # Display the final source citations.
            st.markdown("### Sources")

            if citations:
                for index, citation in enumerate(citations, start=1):
                    st.markdown(f"{index}. {citation}")
            else:
                st.info("No source citations available.")
