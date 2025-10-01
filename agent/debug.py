from agent.config import Config
from agent.document_loader import DocumentLoader
from agent.vector_store import VectorStore

def debug_documents():
    print("="*60)
    print("DEBUG: Document Content Inspection")
    print("="*60)
    
    loader = DocumentLoader(Config.DOCS_PATH)
    documents = loader.load_all_documents()
    
    for i, doc in enumerate(documents, 1):
        print(f"\n{'='*60}")
        print(f"Document {i}: {doc['source']} ({doc['type']})")
        print(f"{'='*60}")
        print(f"Content length: {len(doc['content'])} characters")
        print(f"\nFull content:")
        print(doc['content'])
        print(f"\n{'='*60}")
    
    return documents

def debug_chunks(documents):
    print("\n" + "="*60)
    print("DEBUG: Chunk Inspection")
    print("="*60)
    
    vector_store = VectorStore(
        model_name=Config.EMBEDDING_MODEL,
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP
    )
    
    print(f"\nChunk settings:")
    print(f"- Chunk size: {Config.CHUNK_SIZE} words")
    print(f"- Overlap: {Config.CHUNK_OVERLAP} words")
    
    for doc in documents:
        chunks = vector_store.chunk_text(doc['content'], doc['source'])
        print(f"\n{doc['source']}: {len(chunks)} chunks")
        for i, chunk in enumerate(chunks, 1):
            word_count = len(chunk['text'].split())
            print(f"  Chunk {i}: {word_count} words - {chunk['text'][:100]}...")
    
    vector_store.build_index(documents)
    
    return vector_store

def debug_retrieval(vector_store):
    print("\n" + "="*60)
    print("DEBUG: Retrieval Test")
    print("="*60)
    
    test_queries = [
        "What feature was added in Release 2.3?",
        "canary code",
        "refund window"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        results = vector_store.search(query, top_k=3)
        print(f"Retrieved {len(results)} chunks:")
        for i, (text, source, distance) in enumerate(results, 1):
            print(f"\n  Result {i} (distance: {distance:.4f}):")
            print(f"  Source: {source}")
            print(f"  Text: {text[:200]}...")

if __name__ == "__main__":
    documents = debug_documents()
    vector_store = debug_chunks(documents)
    debug_retrieval(vector_store)