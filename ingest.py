import sys
import os
import qdrant_client
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Document
from llama_index.vector_stores.qdrant import QdrantVectorStore
from markitdown import MarkItDown
from config import init_settings
from chunking_strategies import get_chunker

# Initialize global settings
init_settings()

def load_and_process_file(file_path: str, use_cleaner: bool):
    """
    Loads the file. 
    If use_cleaner is True, converts PDF to Markdown using MarkItDown.
    If False, uses standard LlamaIndex loader (raw text).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} not found.")

    if use_cleaner:
        print("🧹 Cleaning text with MarkItDown (PDF -> Markdown)...")
        md = MarkItDown()
        result = md.convert(file_path)
        
        # Create a LlamaIndex Document manually from the cleaned string
        # We add metadata to track that this was cleaned
        text_content = result.text_content
        return [Document(text=text_content, metadata={"source": file_path, "type": "markdown_clean"})]
    else:
        print("📦 Loading raw text with SimpleDirectoryReader...")
        return SimpleDirectoryReader(input_files=[file_path]).load_data()

def ingest_document(file_path: str, strategy: str, use_cleaner: bool):
    """
    Main ingestion pipeline.
    """
    
    # Define suffixes for clarity
    clean_suffix = "clean" if use_cleaner else "raw"
    
    print(f"\n🚀 STARTING INGESTION: Strategy={strategy.upper()} | Mode={clean_suffix.upper()}")

    # 1. Load Data (Raw or Cleaned)
    try:
        documents = load_and_process_file(file_path, use_cleaner)
        print(f"📄 Loaded {len(documents)} document object(s).")
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return

    # 2. Get Chunker
    splitter = get_chunker(strategy)

    # 3. Connect to Qdrant
    client = qdrant_client.QdrantClient(url="http://localhost:6333")

    # Collection Name Example: 'rag_recursive_clean' or 'rag_fixed_raw'
    collection_name = f"rag_{strategy}_{clean_suffix}"
    
    # Check if collection exists and delete it to ensure fresh ingestion
    if client.collection_exists(collection_name):
        print(f"🗑️  Collection '{collection_name}' exists. Deleting it...")
        client.delete_collection(collection_name)
    
    # 4. Create Vector Store
    vector_store = QdrantVectorStore(
        client=client, 
        collection_name=collection_name
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 5. Indexing
    print(f"⚙️  Indexing into Qdrant collection: '{collection_name}'...")
    
    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        transformations=[splitter],
        show_progress=True
    )

    print(f"✅ Success! Collection '{collection_name}' created.\n")

if __name__ == "__main__":
    # Usage: python ingest.py [strategy] [clean/raw]
    # Example: python ingest.py recursive clean
    
    target_strategy = "fixed"
    use_cleaner = False # Default to raw

    if len(sys.argv) > 1:
        target_strategy = sys.argv[1]
    
    if len(sys.argv) > 2:
        mode = sys.argv[2].lower()
        if mode == "clean":
            use_cleaner = True
        elif mode == "raw":
            use_cleaner = False
        else:
            print("⚠️ Unknown mode. Use 'clean' or 'raw'. Defaulting to raw.")

    ingest_document("documento.pdf", target_strategy, use_cleaner)