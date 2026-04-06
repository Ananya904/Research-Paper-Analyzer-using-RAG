import streamlit as st
import ollama
from sentence_transformers import SentenceTransformer
import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="RAG Q&A", page_icon="📚")
st.title("📚 Chat with your Document")

# ------------------ LOAD MODELS ------------------
@st.cache_resource
def load_models():
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    chroma_client = chromadb.Client()
    return embedding_model, chroma_client

embedding_model, client = load_models()

# ------------------ SESSION STATE ------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "collection_created" not in st.session_state:
    st.session_state.collection_created = False

# ------------------ FILE UPLOAD ------------------
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file and not st.session_state.collection_created:
    os.makedirs("data", exist_ok=True)
    pdf_path = f"data/{uploaded_file.name}"

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("Processing document..."):

        # Load PDF
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = splitter.split_documents(documents)

        # Create embeddings
        texts = [c.page_content for c in chunks]
        embeddings = embedding_model.encode(texts)

        # Store in ChromaDB
        collection = client.get_or_create_collection("docs")

        collection.add(
            ids=[f"doc_{i}" for i in range(len(chunks))],
            documents=texts,
            embeddings=embeddings.tolist()
        )

        st.session_state.collection_created = True

    st.success(f"✅ Processed {len(documents)} pages")

# ------------------ CHAT INTERFACE ------------------
if st.session_state.collection_created:

    collection = client.get_or_create_collection("docs")

    # Display chat history
    for chat in st.session_state.chat_history:
        if chat["role"] == "user":
            with st.chat_message("user"):
                st.write(chat["content"])
        else:
            with st.chat_message("assistant"):
                st.write(chat["content"])

    # Chat input (FIXED UI)
    question = st.chat_input("Ask your question...")

    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.spinner("Thinking..."):

            # Retrieve relevant chunks
            query_emb = embedding_model.encode([question])[0]

            results = collection.query(
                query_embeddings=[query_emb.tolist()],
                n_results=2
            )

            context = "\n\n".join(results['documents'][0])

            # Limit history (avoid crash)
            history_text = ""
            for chat in st.session_state.chat_history[-4:]:
                if chat["role"] == "user":
                    history_text += f"User: {chat['content']}\n"
                else:
                    history_text += f"Assistant: {chat['content']}\n"

            # Prompt
            prompt = f"""
Context:
{context}

Conversation:
{history_text}

User: {question}
Assistant:
"""

            try:
                response = ollama.chat(
                    model="mistral",  # use mistral for stability
                    messages=[{"role": "user", "content": prompt}]
                )

                answer = response["message"]["content"]

            except Exception as e:
                answer = "⚠️ Model error. Please try again or restart Ollama."
                st.error(str(e))

        # Display answer
        with st.chat_message("assistant"):
            st.write(answer)

            # Sources inside chat
            with st.expander("📄 Sources"):
                for i, doc in enumerate(results['documents'][0], 1):
                    st.write(f"**Source {i}:**")
                    st.write(doc[:300])
                    st.divider()

        # Save chat history
        st.session_state.chat_history.append(
            {"role": "user", "content": question}
        )
        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer}
        )

else:
    st.info("👆 Upload a PDF to start chatting")

# ------------------ FOOTER ------------------
st.markdown("---")
st.caption("Built with Streamlit + Ollama + ChromaDB")