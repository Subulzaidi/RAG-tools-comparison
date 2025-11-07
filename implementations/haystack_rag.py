import os
import sys
import json
from typing import List, Dict, Any

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.import_helper import safe_import, setup_environment

class HaystackRAG:
    def __init__(self, data_path: str = "data/knowledge_base"):
        setup_environment()
        self.data_path = data_path
        self.document_store = None
        self.retriever = None
        
    def setup_rag_system(self):
        """Initialize the RAG system with documents"""
        try:
            # Try to import Haystack components
            InMemoryDocumentStore = safe_import("haystack.document_stores", "InMemoryDocumentStore")
            BM25Retriever = safe_import("haystack.nodes", "BM25Retriever")
            Document = safe_import("haystack.schema", "Document")
            
            if not all([InMemoryDocumentStore, BM25Retriever, Document]):
                print("Haystack components not available")
                return False
            
            # Load and prepare documents
            documents = []
            for filename in os.listdir(self.data_path):
                if filename.endswith('.txt'):
                    filepath = os.path.join(self.data_path, filename)
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    doc = Document(
                        content=content,
                        meta={"filename": filename, "source": filepath}
                    )
                    documents.append(doc)
            
            print(f"Loaded {len(documents)} documents for Haystack")
            
            # Create document store and retriever
            self.document_store = InMemoryDocumentStore()
            self.document_store.write_documents(documents)
            self.retriever = BM25Retriever(document_store=self.document_store)
            
            print("Haystack RAG system setup completed")
            return True
            
        except Exception as e:
            print(f"Error setting up Haystack RAG: {e}")
            return False
    
    def query(self, question: str) -> Dict[str, Any]:
        """Query the RAG system"""
        if not self.retriever:
            return {"error": "Haystack RAG system not available"}
        
        try:
            retrieved_docs = self.retriever.retrieve(query=question, top_k=3)
            
            # Create simple answer from retrieved content
            answer = "Based on retrieved documents: "
            for i, doc in enumerate(retrieved_docs[:2]):
                answer += f"Document {i+1}: {doc.content[:100]}... "
            
            sources = []
            for doc in retrieved_docs:
                sources.append({
                    'content': doc.content[:200] + "...",
                    'metadata': doc.meta,
                    'score': doc.score
                })
            
            return {
                "answer": answer,
                "sources": sources
            }
                
        except Exception as e:
            return {"error": f"Haystack query failed: {e}"}

def run_haystack_demo():
    """Demo function to test Haystack RAG"""
    rag = HaystackRAG()
    
    print("Testing Haystack RAG system...")
    if rag.setup_rag_system():
        test_queries = [
            "What is Corrective RAG?",
            "Compare different RAG architectures"
        ]
        
        for query in test_queries:
            print(f"\nQuery: {query}")
            response = rag.query(query)
            
            if "error" not in response:
                print(f"Answer: {response['answer'][:200]}...")
                print(f"Sources: {len(response['sources'])}")
            else:
                print(f"Error: {response['error']}")
    else:
        print("Haystack is not available on this system")

if __name__ == "__main__":
    run_haystack_demo()