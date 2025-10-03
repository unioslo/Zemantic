import os
import logging
from pathlib import Path
from typing import List, Tuple, Optional
import gradio as gr
from llama_cpp import Llama
import chromadb
from chromadb.config import Settings

# Configure logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# Environment variables
MODEL_PATH = os.environ["MODEL_PATH"]
STORAGE_DIR = os.environ["STORAGE_DIR"]
PORT = int(os.environ["OOD_PORT"])
USE_GPU = int(os.environ.get("USE_GPU", "0"))
HOST = os.environ.get("HOST", "0.0.0.0")
BASE_PATH = f"/node/{os.environ.get('host', HOST)}/{PORT}"

# RAG Configuration
TOP_K_RETRIEVAL = 10
TOP_K_CONTEXT = 3
MAX_CONTEXT_LENGTH = 2000

logger.info(f"Initializing Zemantic")
logger.info(f"  LLM Model: {MODEL_PATH}")
logger.info(f"  Storage Dir: {STORAGE_DIR}")
logger.info(f"  GPU Enabled: {bool(USE_GPU)}")

# Initialize ChromaDB
chroma_db_path = Path(STORAGE_DIR) / "chroma_db"
if not chroma_db_path.exists():
    raise RuntimeError(f"ChromaDB not found at {chroma_db_path}")

chroma_client = chromadb.PersistentClient(
    path=str(chroma_db_path),
    settings=Settings(anonymized_telemetry=False)
)
collection = chroma_client.get_collection(name="zotero_pdfs")
logger.info(f"  ChromaDB loaded: {collection.count()} documents")

# Initialize embedding model
embedding_model_path = Path(STORAGE_DIR) / "models" / "nomic-embed-text-v1.5.Q8_0.gguf"
embedding_model = None

if embedding_model_path.exists():
    logger.info(f"  Loading embedding model: {embedding_model_path.name}")
    try:
        embedding_model = Llama(
            model_path=str(embedding_model_path),
            embedding=True,
            n_ctx=2048,
            n_batch=512,
            n_gpu_layers=(-1 if USE_GPU else 0),
            verbose=False
        )
        logger.info("  Embedding model loaded successfully (llama-cpp-python)")
    except Exception as e:
        logger.warning(f"  Failed to load GGUF embedding model: {e}")
        #from sentence_transformers import SentenceTransformer
        #embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
else:
    logger.warning(f"  Embedding model not found at {embedding_model_path}")
    #from sentence_transformers import SentenceTransformer
    #embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Initialize LLM for generation
logger.info(f"  Loading LLM for generation...")
llm = Llama(
    model_path=MODEL_PATH,
    n_gpu_layers=(-1 if USE_GPU else 0),
    n_ctx=4096,  # Larger context for RAG
    verbose=False
)
logger.info("  LLM loaded successfully")


def get_query_embedding(query: str) -> List[float]:
    """Generate embedding for the user query."""
    if isinstance(embedding_model, Llama):
        # llama-cpp-python embedding
        return embedding_model.embed(query[:2000])
    else:
        pass
        # SentenceTransformer
        # return embedding_model.encode(query, convert_to_numpy=True).tolist()


def retrieve_relevant_documents(query: str, top_k: int = TOP_K_RETRIEVAL) -> List[dict]:
    """Retrieve relevant documents from ChromaDB using vector similarity."""
    try:
        query_embedding = get_query_embedding(query)
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        documents = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                documents.append({
                    'text': doc,
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'distance': results['distances'][0][i] if results['distances'] else 0.0
                })
        
        return documents
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        return []


def simple_rerank(query: str, documents: List[dict], top_k: int = TOP_K_CONTEXT) -> List[dict]:
    query_terms = set(query.lower().split())
    
    for doc in documents:
        doc_terms = set(doc['text'].lower().split())
        overlap = len(query_terms & doc_terms)
        doc['rerank_score'] = doc['distance'] - (overlap * 0.01)
    
    # Sort by rerank score
    reranked = sorted(documents, key=lambda x: x['rerank_score'])
    return reranked[:top_k]


def build_rag_prompt(query: str, context_docs: List[dict]) -> str:
    """Build a RAG prompt with retrieved context."""
    context_parts = []
    
    for i, doc in enumerate(context_docs, 1):
        text = doc['text'][:MAX_CONTEXT_LENGTH]
        metadata = doc['metadata']
        title = metadata.get('title', 'Unknown')
        page = metadata.get('page', '?')
        
        context_parts.append(
            f"[Source {i}: {title}, Page {page}]\n{text}\n"
        )
    
    context_str = "\n".join(context_parts)
    
    prompt = f"""You are a helpful AI assistant with access to a knowledge base of academic PDFs. Use the provided context to answer the user's question accurately. If the context doesn't contain enough information, say so.

Context from knowledge base:
{context_str}

User Question: {query}

Answer (be specific and cite sources when possible):"""
    
    return prompt


def stream_reply(message: str, history: list[tuple[str, str]]):
    """
    Generator that retrieves relevant context and streams LLM response.
    """
    # Retrieve relevant documents
    logger.info(f"Query: {message[:100]}")
    retrieved_docs = retrieve_relevant_documents(message, top_k=TOP_K_RETRIEVAL)
    
    if not retrieved_docs:
        yield "No relevant documents found in the knowledge base. Please check your ChromaDB."
        return
    
    logger.info(f"  Retrieved {len(retrieved_docs)} documents")
    
    # Rerank documents
    reranked_docs = simple_rerank(message, retrieved_docs, top_k=TOP_K_CONTEXT)
    logger.info(f"  Using top {len(reranked_docs)} documents for context")
    
    # Build RAG prompt
    rag_prompt = build_rag_prompt(message, reranked_docs)
    
    # Generate response with streaming
    partial = ""
    try:
        for resp in llm(rag_prompt, max_tokens=800, stop=["\nUser:", "\nQuestion:"], echo=False, stream=True):
            token = resp["choices"][0]["text"]
            if not partial and token.startswith(" "):
                token = token.lstrip()
            partial += token
            yield partial
        
        # Append source citations
        sources_text = "\n\n---\n**Sources:**\n"
        for i, doc in enumerate(reranked_docs, 1):
            meta = doc['metadata']
            title = meta.get('title', 'Unknown')
            page = meta.get('page', '?')
            sources_text += f"{i}. {title} (Page {page})\n"
        
        yield partial + sources_text
        
    except Exception as e:
        logger.error(f"Generation error: {e}")
        yield partial + f"\n\n[Error: {e}]"


# Gradio UI
with gr.Blocks(theme=gr.themes.Soft(), title="RAG-enabled Local LLM") as demo:
    gr.HTML("""
    <link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap'>
    <style>
      body, .gradio-container, .gradio-container * { font-family: 'Roboto','Helvetica Neue',Arial,sans-serif !important; }
    </style>
    """)
    
    gr.Markdown(f"""
    # 🤖 Zemantic: LLM + Vector Database for Research
    
    **LLM Model:** `{Path(MODEL_PATH).name}`  
    **Knowledge Base:** {collection.count()} documents from ChromaDB  
    **Embedding Model:** `{embedding_model_path.name if embedding_model_path.exists() else 'SentenceTransformers fallback'}`
    
    Ask questions about your PDF library and get answers with source citations!
    """)
    
    gr.ChatInterface(
        fn=stream_reply,
        examples=[
            "What are the main topics covered in the documents?",
            "Summarize the key findings from the research papers.",
            "What methods were used in the studies?"
        ],
        retry_btn="🔄 Retry",
        undo_btn="↩️ Undo",
        clear_btn="🗑️ Clear",
    )

AUTH_USERNAME = os.environ.get("GRADIO_USERNAME")
AUTH_PASSWORD = os.environ.get("GRADIO_PASSWORD")
auth_credentials = None
if AUTH_USERNAME and AUTH_PASSWORD:
    auth_credentials = (AUTH_USERNAME, AUTH_PASSWORD)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=PORT,
        show_api=False,
        share=False,
        root_path=BASE_PATH,
        auth=auth_credentials,
    )
