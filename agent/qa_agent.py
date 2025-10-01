from groq import Groq
from typing import List, Tuple, Dict
from agent.config import Config

class QAAgent:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.client = Groq(api_key=Config.GROQ_API_KEY)
        self.model = Config.GROQ_MODEL
    
    def create_prompt(self, question: str, context_chunks: List[Tuple[str, str, float]]) -> str:
        context_text = ""
        sources_list = []
        
        for i, (chunk_text, source, distance) in enumerate(context_chunks, 1):
            context_text += f"\n[Document {i}: {source}]\n{chunk_text}\n"
            sources_list.append(source)
        
        prompt = f"""You are a helpful assistant that answers questions based on the provided context.

Context from documents:
{context_text}

Question: {question}

Instructions:
- Answer the question using ONLY the information in the context above
- Provide exact text from documents when asked for specific codes, strings, or identifiers
- Be concise and accurate
- After your answer, on a new line write exactly: SOURCE: <filename>
- Replace <filename> with the actual document name that contains the answer
- If the answer is not in the context, say "I cannot find this information in the provided documents" and write SOURCE: none

Answer:"""
        
        return prompt, sources_list
    
    def answer_question(self, question: str, top_k: int = 3) -> Dict[str, any]:
        retrieved_chunks = self.vector_store.search(question, top_k=top_k)
        
        prompt, sources_list = self.create_prompt(question, retrieved_chunks)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=300
            )
            
            full_response = response.choices[0].message.content.strip()
            
            # Parse answer and source
            if "SOURCE:" in full_response:
                parts = full_response.split("SOURCE:")
                answer = parts[0].strip()
                source_text = parts[1].strip().lower()
                
                # Extract actual source filename
                sources = []
                for src in sources_list:
                    if src.lower() in source_text or source_text in src.lower():
                        sources = [src]
                        break
                
                if not sources:
                    sources = [sources_list[0]]
            else:
                answer = full_response
                sources = [sources_list[0]]
            
            return {
                "answer": answer,
                "sources": sources
            }
        
        except Exception as e:
            print(f"Error calling Groq API: {e}")
            return {
                "answer": f"Error generating answer: {str(e)}",
                "sources": sources_list[:1] if sources_list else []
            }