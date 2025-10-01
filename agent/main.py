import json
import pandas as pd
from agent.config import Config
from agent.document_loader import DocumentLoader
from agent.vector_store import VectorStore
from agent.qa_agent import QAAgent

def main():
    print("="*60)
    print("RAG AGENT - PART B")
    print("="*60)
    
    Config.validate()
    print("Configuration validated")
    
    print("\n[1/5] Loading documents...")
    loader = DocumentLoader(Config.DOCS_PATH)
    documents = loader.load_all_documents()
    
    if not documents:
        raise ValueError("No documents loaded!")
    
    print("\n[2/5] Building vector store...")
    vector_store = VectorStore(
        model_name=Config.EMBEDDING_MODEL,
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP
    )
    vector_store.build_index(documents)
    
    print("\n[3/5] Initializing QA Agent...")
    qa_agent = QAAgent(vector_store)
    
    print("\n[4/5] Loading questions...")
    questions_df = pd.read_csv(Config.QUESTIONS_PATH)
    print(f"Loaded {len(questions_df)} questions")
    
    print("\n[5/5] Generating answers...")
    answers = {}
    full_results = {}
    
    for idx, row in questions_df.iterrows():
        qid = str(row['qid'])
        question = row['question']
        
        print(f"\nQ{qid}: {question}")
        
        result = qa_agent.answer_question(question, top_k=Config.TOP_K_RETRIEVAL)
        
        answers[qid] = result["answer"]
        full_results[qid] = result
        
        print(f"Answer: {result['answer'][:100]}...")
        print(f"Sources: {', '.join(result['sources'])}")
    
    print(f"\n[6/6] Saving answers to {Config.OUTPUT_PATH}...")
    with open(Config.OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(answers, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*60)
    print("RAG AGENT COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"\nAnswers saved to: {Config.OUTPUT_PATH}")
    print(f"Total questions answered: {len(answers)}")
    
    canary_found = False
    canary_code = "cace5e75f2"
    for qid, answer_text in answers.items():
        if canary_code in answer_text.lower() or 'canary' in answer_text.lower():
            canary_found = True
            print(f"\nCANARY DETECTED in answer for Q{qid}!")
    
    if not canary_found:
        print("\nWARNING: Canary string not detected in any answer")

if __name__ == "__main__":
    main()