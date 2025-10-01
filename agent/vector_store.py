import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from typing import List, Dict, Tuple

class VectorStore:
    def __init__(self, model_name: str, chunk_size: int = 512, chunk_overlap: int = 50):
        self.model = SentenceTransformer(model_name)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks = []
        self.index = None
    
    def chunk_text(self, text: str, source: str) -> List[Dict[str, str]]:
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            if chunk_text.strip():
                chunks.append({
                    'text': chunk_text,
                    'source': source
                })
        
        return chunks
    
    def build_index(self, documents: List[Dict[str, str]]):
        print("\nChunking documents...")
        for doc in documents:
            doc_chunks = self.chunk_text(doc['content'], doc['source'])
            self.chunks.extend(doc_chunks)
        
        print(f"Total chunks: {len(self.chunks)}")
        
        print("Creating embeddings...")
        texts = [chunk['text'] for chunk in self.chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        print("Building FAISS index...")
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))
        
        print(f"FAISS index built with {self.index.ntotal} vectors")
    
    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.chunks):
                chunk = self.chunks[idx]
                results.append((chunk['text'], chunk['source'], float(distance)))
        
        return results