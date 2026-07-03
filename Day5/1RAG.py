import os
import sys
import warnings
 
# --- SILENCE DEPRECATION WARNINGS AND SYSTEM LOGS ---
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*langchain-community.*")
os.environ["USER_AGENT"] = "MyStreamlitRAGApp/1.0"
 
import streamlit as cls
from dotenv import load_dotenv
 
# LangChain Core & Modern Utility Imports
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
 
# Models & Vector Stores
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
 
# Standard utilities for parsing text, pdf, and web URLs
import urllib.request
from bs4 import BeautifulSoup
from langchain_community.document_loaders import PyPDFLoader, TextLoader
 
# Load environment variables
load_dotenv()
 
# --- STREAMLIT UI CONFIGURATION ---
cls.set_page_config(page_title="Ollama RAG App", layout="wide")
cls.title("🤖 Multi-Source Ollama RAG Application")
 
# Initialize persistent session states
if "vector_store" not in cls.session_state:
    cls.session_state.vector_store = None
if "docs" not in cls.session_state:
    cls.session_state.docs = []
 
# --- SIDEBAR CONFIGURATION ---
with cls.sidebar:
    cls.header("⚙️ Configuration Settings")
   
    chunk_size = cls.slider("Chunk Size", min_value=100, max_value=2000, value=500, step=50)
    chunk_overlap = cls.slider("Chunk Overlap", min_value=0, max_value=500, value=50, step=10)
    temperature = cls.slider("LLM Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
   
    cls.divider()
    cls.header("📂 Data Ingestion")
    source_type = cls.selectbox("Select Source Type", ["PDF", "TXT", "URL", "Raw Text"])
   
    # Process PDF Files
    if source_type == "PDF":
        uploaded_file = cls.file_uploader("Upload PDF file", type=["pdf"])
        if uploaded_file:
            temp_path = f"temp_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getvalue())
            try:
                loader = PyPDFLoader(temp_path)
                cls.session_state.docs = loader.load()
                cls.success("PDF loaded successfully into memory!")
            except Exception as e:
                cls.error(f"Error parsing PDF: {e}")
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
           
    # Process Text Files (Fixed with explicit UTF-8 Encoding)
    elif source_type == "TXT":
        uploaded_file = cls.file_uploader("Upload TXT file", type=["txt"])
        if uploaded_file:
            temp_path = f"temp_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getvalue())
            try:
                # FIXED: Added encoding parameter to resolve the RuntimeError
                loader = TextLoader(temp_path, encoding="utf-8")
                cls.session_state.docs = loader.load()
                cls.success("Text file loaded successfully into memory!")
            except Exception as e:
                cls.error(f"Error parsing text file: {e}")
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
           
    # Process URLs cleanly via BeautifulSoup
    elif source_type == "URL":
        url_input = cls.text_input("Enter URL (e.g., https://example.com)")
        if url_input and cls.button("Fetch URL Content"):
            try:
                req = urllib.request.Request(url_input, headers={'User-Agent': 'Mozilla/5.0'})
                html = urllib.request.urlopen(req).read()
                soup = BeautifulSoup(html, features="html.parser")
                text = soup.get_text(separator="\n", strip=True)
                # FIXED: Saved directly to session state
                cls.session_state.docs = [Document(page_content=text, metadata={"source": url_input})]
                cls.success("URL Content Loaded Successfully!")
            except Exception as e:
                cls.error(f"Error fetching URL: {e}")
               
    # Process Direct Copied Text
    elif source_type == "Raw Text":
        raw_text = cls.text_area("Paste text content here...", height=200)
        if raw_text and cls.button("Process Text"):
            # FIXED: Saved directly to session state
            cls.session_state.docs = [Document(page_content=raw_text, metadata={"source": "raw_text"})]
            cls.success("Raw text caught and prepared!")
 
    cls.divider()
    process_btn = cls.button("🚀 Index & Process Document", use_container_width=True)
 
# --- MODEL INITIALIZATION ---
embeddings = OllamaEmbeddings(model="nomic-embed-text")
model = ChatOllama(
    model="gpt-oss:120b-cloud",
    temperature=temperature,
    base_url=os.environ.get("OLLAMA_BASE_URL", "https://ollama.com")
)
 
# Processing logic execution block
if process_btn and cls.session_state.docs:
    with cls.spinner("Splitting text and building FAISS index..."):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        split_docs = text_splitter.split_documents(cls.session_state.docs)
       
        # Build Vector Store
        cls.session_state.vector_store = FAISS.from_documents(split_docs, embeddings)
        cls.success(f"Successfully processed {len(split_docs)} chunks! Ready to ask questions.")
elif process_btn and not cls.session_state.docs:
    cls.warning("Please provide a valid source file, input a URL, or add text, then trigger processing.")
 
# --- CHAT INTERFACE ---
cls.header("💬 Ask Your Knowledge Base")
 
if cls.session_state.vector_store is not None:
    user_query = cls.text_input("Enter your question based on the processed files:")
   
    if user_query:
        with cls.spinner("Thinking..."):
            retriever = cls.session_state.vector_store.as_retriever(search_kwargs={"k": 4})
           
            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)
           
            system_prompt = (
                "You are an assistant for question-answering tasks. "
                "Use the following pieces of retrieved context to answer "
                "the question. If you don't know the answer, say that you "
                "don't know.\n\n"
                "Context:\n{context}"
            )
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{input}"),
            ])
           
            # Explicit LCEL Pipeline structure
            rag_chain = (
                {
                    "context": retriever | format_docs,
                    "input": RunnablePassthrough()
                }
                | prompt
                | model
                | StrOutputParser()
            )
           
            # Execute pipeline and render answer
            answer = rag_chain.invoke(user_query)
            cls.subheader("Answer:")
            cls.write(answer)
           
            # Context rendering for transparency
            retrieved_chunks = retriever.invoke(user_query)
            with cls.expander("🔍 View Context Sources"):
                for doc in retrieved_chunks:
                    cls.write(f"**Source:** {doc.metadata.get('source', 'Unknown')}")
                    cls.caption(doc.page_content)
                    cls.divider()
else:
    cls.info("Please configure, load, and click 'Index & Process Document' in the sidebar to start asking questions.")
 