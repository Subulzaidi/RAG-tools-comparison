import os
import sys
import json
from typing import List, Dict, Any

class LangChainRAG:
    """
    LangChain RAG implementation with fallback
    """
    def __init__(self, data_path: str = "data/knowledge_base"):
        self.data_path = data_path
        self.documents = []
        
    def setup_rag_system(self):
        """Initialize the RAG system"""
        try:
            # Load documents manually
            self.documents = []
            for filename in os.listdir(self.data_path):
                if filename.endswith('.txt'):
                    filepath = os.path.join(self.data_path, filename)
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()
                    self.documents.append({
                        'content': content,
                        'filename': filename,
                        'filepath': filepath
                    })
            
            print(f"Loaded {len(self.documents)} documents")
            
            # Try to use LangChain components if available
            if self._try_langchain_components():
                print("Using LangChain components")
            else:
                print("Using simple keyword-based retrieval")
            
            print("LangChain RAG system setup completed")
            return True
            
        except Exception as e:
            print(f"Error setting up LangChain RAG: {e}")
            return False
    
    def _try_langchain_components(self):
        """Try to use LangChain components if available"""
        try:
            # Try to import and use embeddings
            from langchain_community.embeddings import HuggingFaceEmbeddings
            from langchain_community.vectorstores import FAISS
            
            # Create documents for LangChain
            from langchain.schema import Document
            lc_documents = []
            for doc in self.documents:
                lc_documents.append(Document(
                    page_content=doc['content'],
                    metadata={"source": doc['filepath'], "filename": doc['filename']}
                ))
            
            # Create embeddings and vector store
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            
            self.vectorstore = FAISS.from_documents(lc_documents, embeddings)
            self.retriever = self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 3}
            )
            
            self.use_langchain = True
            return True
            
        except Exception as e:
            print(f"LangChain components not available: {e}")
            self.use_langchain = False
            return False
    
    def query(self, question: str) -> Dict[str, Any]:
        """Query the RAG system"""
        if not self.documents:
            return {"error": "RAG system not initialized"}
        
        try:
            if hasattr(self, 'use_langchain') and self.use_langchain:
                # Use LangChain retriever
                docs = self.retriever.get_relevant_documents(question)
                
                answer_content = "Based on the retrieved information: "
                for i, doc in enumerate(docs[:2]):
                    content_preview = doc.page_content[:150]
                    answer_content += f"Document {i+1}: {content_preview}... "
                
                source_docs = []
                for doc in docs[:3]:
                    source_docs.append({
                        'content': doc.page_content[:200] + "...",
                        'metadata': doc.metadata
                    })
            else:
                # Use simple keyword matching
                question_lower = question.lower()
                relevant_docs = []
                
                for doc in self.documents:
                    content_lower = doc['content'].lower()
                    # Simple keyword matching with scoring
                    score = 0
                    for word in question_lower.split():
                        if len(word) > 3:  # Only count meaningful words
                            score += content_lower.count(word)
                    
                    if score > 0:
                        relevant_docs.append({
                            'content': doc['content'],
                            'score': score,
                            'filename': doc['filename']
                        })
                
                # Sort by score and take top 3
                relevant_docs.sort(key=lambda x: x['score'], reverse=True)
                top_docs = relevant_docs[:3]
                
                answer_content = "Based on relevant documents: "
                source_docs = []
                
                for i, doc in enumerate(top_docs):
                    answer_content += f"Document {i+1}: {doc['content'][:100]}... "
                    source_docs.append({
                        'content': doc['content'][:200] + "...",
                        'score': doc['score'],
                        'filename': doc['filename']
                    })
            
            return {
                "answer": answer_content,
                "sources": source_docs
            }
            
        except Exception as e:
            return {"error": f"Query failed: {e}"}

def run_demo():
    """Demo the LangChain RAG"""
    rag = LangChainRAG()
    
    print("Setting up LangChain RAG system...")
    if rag.setup_rag_system():
        test_queries = [
            "What is the difference between Traditional RAG and Self-RAG?",
            "How does GraphRAG work?",
            "What evaluation metrics are used for RAG systems?"
        ]
        
        for query in test_queries:
            print(f"\nQuery: {query}")
            response = rag.query(query)
            
            if "error" not in response:
                print(f"Answer: {response['answer'][:200]}...")
                print(f"Sources: {len(response['sources'])}")
                for i, source in enumerate(response['sources']):
                    if 'score' in source:
                        print(f"  Source {i+1} (score: {source['score']}): {source['content']}")
                    else:
                        print(f"  Source {i+1}: {source['content']}")
            else:
                print(f"Error: {response['error']}")

if __name__ == "__main__":
    run_demo()