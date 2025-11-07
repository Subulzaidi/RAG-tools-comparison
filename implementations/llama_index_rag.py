import os
import sys
import json
from typing import List, Dict, Any

class LlamaIndexRAG:
    """
    LlamaIndex RAG implementation with fallback
    """
    def __init__(self, data_path: str = "data/knowledge_base"):
        self.data_path = data_path
        self.index = None
        self.retriever = None
        
    def setup_rag_system(self):
        """Initialize the RAG system"""
        try:
            # Import core components
            from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
            from llama_index.core.node_parser import SentenceSplitter
            
            # Load documents
            documents = SimpleDirectoryReader(self.data_path).load_data()
            print(f"Loaded {len(documents)} documents")
            
            # Use simple text splitter
            node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)
            
            # Create index with minimal settings
            self.index = VectorStoreIndex.from_documents(
                documents,
                node_parser=node_parser,
                show_progress=True
            )
            
            # Create retriever
            self.retriever = self.index.as_retriever(similarity_top_k=3)
            
            print("LlamaIndex RAG system setup completed")
            return True
            
        except Exception as e:
            print(f"Error setting up LlamaIndex RAG: {e}")
            # Fallback to manual implementation
            return self._setup_fallback()
    
    def _setup_fallback(self):
        """Fallback implementation without LlamaIndex"""
        try:
            print("Using fallback implementation...")
            self.documents = []
            for filename in os.listdir(self.data_path):
                if filename.endswith('.txt'):
                    filepath = os.path.join(self.data_path, filename)
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()
                    self.documents.append({
                        'content': content,
                        'filename': filename
                    })
            
            print(f"Fallback: Loaded {len(self.documents)} documents")
            return True
            
        except Exception as e:
            print(f"Fallback setup failed: {e}")
            return False
    
    def query(self, question: str) -> Dict[str, Any]:
        """Query the RAG system"""
        if not self.retriever and not hasattr(self, 'documents'):
            return {"error": "RAG system not initialized"}
        
        try:
            if self.retriever:
                # Use LlamaIndex retriever
                nodes = self.retriever.retrieve(question)
                
                # Create answer from nodes
                answer_parts = []
                sources = []
                
                for i, node in enumerate(nodes):
                    content = node.node.get_content()
                    answer_parts.append(f"Document {i+1}: {content[:100]}...")
                    sources.append({
                        'content': content[:200] + "...",
                        'score': node.score,
                        'metadata': getattr(node.node, 'metadata', {})
                    })
                
                answer = "Retrieved information: " + " ".join(answer_parts)
                
            else:
                # Use fallback keyword matching
                question_lower = question.lower()
                relevant_docs = []
                
                for doc in self.documents:
                    content_lower = doc['content'].lower()
                    # Simple keyword matching
                    score = sum(1 for word in question_lower.split() if word in content_lower)
                    if score > 0:
                        relevant_docs.append({
                            'content': doc['content'],
                            'score': score,
                            'filename': doc['filename']
                        })
                
                # Sort and take top 3
                relevant_docs.sort(key=lambda x: x['score'], reverse=True)
                top_docs = relevant_docs[:3]
                
                answer = "Based on relevant documents: "
                sources = []
                
                for i, doc in enumerate(top_docs):
                    answer += f"Document {i+1}: {doc['content'][:100]}... "
                    sources.append({
                        'content': doc['content'][:200] + "...",
                        'score': doc['score'],
                        'filename': doc['filename']
                    })
            
            return {
                "answer": answer,
                "sources": sources
            }
            
        except Exception as e:
            return {"error": f"Query failed: {e}"}

def run_demo():
    """Demo the LlamaIndex RAG"""
    rag = LlamaIndexRAG()
    
    print("Setting up LlamaIndex RAG system...")
    if rag.setup_rag_system():
        test_queries = [
            "What is RAG?",
            "Explain Traditional RAG",
            "What are RAG tools?"
        ]
        
        for query in test_queries:
            print(f"\nQuery: {query}")
            response = rag.query(query)
            
            if "error" not in response:
                print(f"Answer: {response['answer'][:200]}...")
                print(f"Sources: {len(response['sources'])}")
                for i, source in enumerate(response['sources']):
                    print(f"  Source {i+1} (score: {source['score']}): {source['content']}")
            else:
                print(f"Error: {response['error']}")

if __name__ == "__main__":
    run_demo()