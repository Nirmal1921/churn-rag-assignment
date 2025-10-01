import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GROQ_API_KEY = os.getenv('GROQ_API_KEY')
    GROQ_MODEL = 'llama-3.3-70b-versatile'
    
    DOCS_PATH = 'C:\projects\churn-rag-assignment\data\docs'
    QUESTIONS_PATH = 'C:\\projects\\churn-rag-assignment\\data\\rag_eval_questions.csv'
    OUTPUT_PATH = 'C:\\projects\\churn-rag-assignment\\answers.json'
    
    EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
    CHUNK_SIZE = 512
    CHUNK_OVERLAP = 50
    TOP_K_RETRIEVAL = 3
    
    @classmethod
    def validate(cls):
        if not cls.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        return True