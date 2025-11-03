import streamlit as st
from app.ui import pdf_uploader
from app.pdf_utils import extract_text_from_pdf
from app.vectorstore_utils import create_faiss_index, retrieve_relevant_docs
from app.chat_utils import get_chat_model, ask_chat_model
from app.config import EURI_API_KEY
from langchain_text_splitters.character import RecursiveCharacterTextSplitter

import time

# Page layout
st.set_page_config(
    page_title="MediChat Pro - Medical Document Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS for beautification
st.markdown("""
<style>
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .chat-message.user {
        background-color: #2b313e;
        color: white;
    }
    .chat-message.assistant {
        background-color: #f0f2f6;
        color: black;
    }
    .chat-message .avatar {
        width: 2rem;
        height: 2rem;
        border-radius: 50%;
        margin-right: 0.5rem;
    }
    .chat-message .message {
        flex: 1;
    }
    .chat-message .timestamp {
        font-size: 0.8rem;
        opacity: 0.7;
        margin-top: 0.5rem;
    }
    .stButton > button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 0.5rem;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #ff3333;
    }
    .upload-section {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .status-success {
        background-color: #d4edda;
        color: #155724;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_model" not in st.session_state:
    st.session_state.chat_model = None


st.markdown("""
<div style="text-align: center; padding: 2rem 0;">
    <h1 style="color: #ff4b4b; font-size: 3rem; margin-bottom: 0.5rem;">🏥 MediChat Pro</h1>
    <p style="font-size: 1.2rem; color: #666; margin-bottom: 2rem;">Your Intelligent Medical Document Assistant</p>
</div>
""", unsafe_allow_html=True)

# Sidebar for document upload
with st.sidebar:
    st.markdown("### 📁 Document Upload")
    st.markdown("Upload your medical documents to start chatting!")

    uploaded_files = pdf_uploader()

    if uploaded_files:
        st.success(f"📄 {len(uploaded_files)} document(s) uploaded")

        # Process documents
        if st.button("🚀 Process Documents", type="primary"):
            with st.spinner("Processing your medical documents..."):
                # Extract text from all PDFs
                all_texts = []
                for file in uploaded_files:
                    text = extract_text_from_pdf(file)
                    all_texts.append(text)

                # Split texts into chunks
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200,
                    length_function=len,
                )

                chunks = []
                for text in all_texts:
                    chunks.extend(text_splitter.split_text(text))

                # create FAISS index
                vectorstore = create_faiss_index(chunks)
                st.session_state.vectorstore = vectorstore
                """
                1. You have a large list of text-snippets (called chunks). This function takes all those snippets and 
                   builds something called an index using a tool called FAISS. An “index” here means a smart structure 
                   that helps the system find which text snippets are most similar to any new text you give it.
                    - FAISS is a library used for fast similarity search of many data items (vectors) so you can quickly retrieve 
                      things that are “close” or “relevant”.
                    - In this context, each text snippet is transformed into a “vector” (a numerical representation) and FAISS 
                      builds an index over those vectors so queries can find nearest matches swiftly.
                
                2. Once this index (“vectorstore”) has been created, it is stored in st.session_state. That means: you keep this 
                   index in memory during your application’s session so that you can reuse it without rebuilding it each time. 
                   It becomes available for later queries.

                """

                # Initialize chat model
                chat_model = get_chat_model(EURI_API_KEY)
                st.session_state.chat_model = chat_model

                st.success("✅ Documents processed successfully!")
                st.balloons()

# Main chat interface
st.markdown("### 💬 Chat with Your Medical Documents")

# Display all past messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        st.caption(message["timestamp"])

# Chat input from user
if prompt := st.chat_input("Ask about your medical documents..."):
    timestamp_user = time.strftime("%H:%M")
    # Add user message to history
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "timestamp": timestamp_user
    })

    # Generate assistant response if possible
    if st.session_state.vectorstore and st.session_state.chat_model:
        timestamp_assoc = time.strftime("%H:%M")
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching documents..."):
                relevant_docs = retrieve_relevant_docs(st.session_state.vectorstore, prompt)
                context = "\n\n".join([doc.page_content for doc in relevant_docs])
                system_prompt = f"""…{context}…User Question: {prompt}…Answer:"""
                response = ask_chat_model(st.session_state.chat_model, system_prompt)
            st.markdown(response)
            st.caption(timestamp_assoc)

        # Add assistant message to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "timestamp": timestamp_assoc
        })
    else:
        timestamp_error = time.strftime("%H:%M")
        with st.chat_message("assistant"):
            st.error("⚠️ Please upload and process documents first!")
            st.caption(timestamp_error)
        # Optionally append error messages to history too if desired


# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9rem;">
    <p>🤖 Powered by GLOBEFT AI & LangChain | 🏥 Medical Document Intelligence</p>
</div>
""", unsafe_allow_html=True) 

