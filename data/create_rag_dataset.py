import os
import json
import pandas as pd
from typing import List, Dict, Any
import numpy as np

class RAGDatasetCreator:
    def __init__(self, data_dir: str = "data"):
        # Use relative path from current directory
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(os.path.join(data_dir, "knowledge_base"), exist_ok=True)
        
    def create_rag_knowledge_base(self):
        """Create comprehensive RAG-related documents for the knowledge base"""
        # ... (keep the same document content as before) ...
        documents = [
            {
                "id": "rag-001",
                "title": "Retrieval-Augmented Generation Fundamentals",
                "content": """
                Retrieval-Augmented Generation (RAG) is a natural language processing technique that combines 
                information retrieval with text generation. RAG was introduced by Meta AI in 2020 to enhance 
                large language models by providing them with access to external knowledge sources.
                
                The core RAG architecture consists of two main components:
                1. Retriever: Responsible for fetching relevant documents from a knowledge base
                2. Generator: A language model that generates responses based on retrieved documents
                """,
                "category": "fundamentals",
                "keywords": ["rag", "retrieval", "generation", "architecture", "fundamentals"]
            },
            # ... (include all other documents from previous version) ...
        ]
        
        # Save documents to JSON in current data directory
        with open(os.path.join(self.data_dir, "rag_knowledge_base.json"), "w") as f:
            json.dump(documents, f, indent=2)
            
        # Create individual text files in knowledge_base subdirectory
        knowledge_base_dir = os.path.join(self.data_dir, "knowledge_base")
        os.makedirs(knowledge_base_dir, exist_ok=True)
        
        for doc in documents:
            filename = f"{doc['id']}_{doc['title'].lower().replace(' ', '_')}.txt"
            filepath = os.path.join(knowledge_base_dir, filename)
            
            with open(filepath, "w", encoding='utf-8') as f:
                f.write(f"Title: {doc['title']}\n")
                f.write(f"Category: {doc['category']}\n")
                f.write(f"Keywords: {', '.join(doc['keywords'])}\n")
                f.write("\nContent:\n")
                f.write(doc['content'])
        
        print(f"Created {len(documents)} RAG knowledge base documents in {knowledge_base_dir}")
        return documents

    def create_evaluation_qa_pairs(self):
        """Create question-answer pairs for evaluating RAG systems"""
        qa_pairs = [
            {
                "question": "What is Retrieval-Augmented Generation and what are its main components?",
                "ground_truth": "Retrieval-Augmented Generation (RAG) is a natural language processing technique that combines information retrieval with text generation. Its main components are a retriever that fetches relevant documents from a knowledge base and a generator that produces responses based on the retrieved documents.",
                "category": "fundamentals",
                "difficulty": "easy",
                "expected_docs": ["rag-001"]
            },
            # ... (include all other QA pairs from previous version) ...
        ]
        
        # Save QA pairs to current data directory
        with open(os.path.join(self.data_dir, "rag_qa_evaluation.json"), "w") as f:
            json.dump(qa_pairs, f, indent=2)
            
        print(f"Created {len(qa_pairs)} evaluation QA pairs in {self.data_dir}")
        return qa_pairs

    # ... (rest of the methods remain the same) ...

def main():
    creator = RAGDatasetCreator()
    
    print("Creating RAG dataset...")
    knowledge_base = creator.create_rag_knowledge_base()
    qa_pairs = creator.create_evaluation_qa_pairs()
    
    print(f"\nDataset Summary:")
    print(f"- Knowledge Base Documents: {len(knowledge_base)}")
    print(f"- Evaluation QA Pairs: {len(qa_pairs)}")
    print(f"- Files created in: {creator.data_dir}/")
    
    # Verify files were created
    import glob
    files = glob.glob(os.path.join(creator.data_dir, "*"))
    print(f"\nFiles in data directory: {[os.path.basename(f) for f in files]}")

if __name__ == "__main__":
    main()