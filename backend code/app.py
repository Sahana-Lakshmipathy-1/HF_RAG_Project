import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline
import torch

# ---------------------------------------------------------
# Streamlit page setup
# ---------------------------------------------------------
st.set_page_config(page_title="Local Document QA", layout="centered")
st.title("📂 Local RAG App (Hugging Face & FAISS)")
st.write("Upload a PDF document and ask questions entirely offline.")


# ---------------------------------------------------------
# Load and cache the heavy local models
# @st.cache_resource ensures these only load once per session,
# not on every rerun (Streamlit reruns the script on each interaction)
# ---------------------------------------------------------
@st.cache_resource
def load_models():
    # 1. Local embedding model — converts text chunks into vectors for similarity search
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # 2. Local generative LLM — small, CPU-friendly model for answering questions
    # Swap in a bigger model (e.g. "meta-llama/Llama-3.2-1B-Instruct") if you have a GPU
    pipe = pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        torch_dtype=torch.float32,
        device_map="auto",
        max_new_tokens=256
    )
    return embeddings, pipe


embeddings_model, llm_pipeline = load_models()

# ---------------------------------------------------------
# File uploader widget
# ---------------------------------------------------------
uploaded_file = st.file_uploader("Upload your PDF document", type=["pdf"])

if uploaded_file is not None:
    # Save the uploaded file to a temporary local path so PyPDFLoader can read it
    temp_file_path = f"temp_{uploaded_file.name}"
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())  # getbuffer(), not get_bytes()

    st.success("Document uploaded successfully!")

    with st.spinner("Processing document into chunks..."):
        # 1. Load and parse the PDF into LangChain Document objects
        loader = PyPDFLoader(temp_file_path)
        docs = loader.load()

        # 2. Split text into overlapping chunks for better retrieval context
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(docs)

        # 3. Embed the chunks and store them in a local FAISS vector index
        vector_store = FAISS.from_documents(chunks, embeddings_model)

    st.info(f"Document processed into {len(chunks)} contextual chunks.")

    # Clean up the temporary file now that it's been indexed
    if os.path.exists(temp_file_path):
        os.remove(temp_file_path)

    # ---------------------------------------------------------
    # Question answering interface
    # ---------------------------------------------------------
    user_question = st.text_input("Ask a question about your document:")

    if user_question:
        with st.spinner("Searching document chunks and formulating answer..."):
            # 4. Semantic search: retrieve the top 3 most relevant chunks
            relevant_docs = vector_store.similarity_search(user_question, k=3)
            context = "\n".join([doc.page_content for doc in relevant_docs])

            # 5. Build the prompt with retrieved context
            prompt = f"""You are a helpful assistant. Answer the user question based strictly on the provided context.

Context:
{context}

Question:
{user_question}

Answer:"""

            # 6. Run inference through the local Hugging Face pipeline
            response = llm_pipeline(prompt)
            generated_text = response[0]['generated_text']

            # The pipeline returns prompt + completion together,
            # so split on "Answer:" to isolate just the model's reply
            answer = generated_text.split("Answer:")[-1].strip()

            # Display the answer
            st.subheader("💡 Answer:")
            st.write(answer)

            # Show the retrieved source chunks for transparency
            with st.expander("🔍 View Retrieved Sources"):
                for idx, doc in enumerate(relevant_docs):
                    st.markdown(f"**Chunk {idx+1}:** {doc.page_content}")