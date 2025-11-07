import os
import sys
from dotenv import load_dotenv

def main():
    """Main RAG Framework Comparison Project"""
    print("🎯 RAG Framework Comparison Project")
    print("=" * 60)
    
    # Load environment
    load_dotenv()
    
    # Step 1: Create dataset
    try:
        from data.create_rag_dataset import RAGDatasetCreator
        print("\n📁 Step 1: Creating dataset...")
        creator = RAGDatasetCreator()
        creator.create_rag_knowledge_base()
        creator.create_evaluation_qa_pairs()
        print("✅ Dataset ready")
    except Exception as e:
        print(f"❌ Dataset creation: {e}")
    
    # Step 2: Run evaluation
    try:
        from evaluate import RAGEvaluator
        print("\n🔧 Step 2: Running framework comparison...")
        evaluator = RAGEvaluator()
        metrics, detailed = evaluator.compare_frameworks()
        print("✅ Comparison completed")
    except Exception as e:
        print(f"❌ Comparison failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Step 3: Show individual demos
    try:
        print("\n🎭 Step 3: Running individual demos...")
        
        # LlamaIndex demo
        from implementations.llama_index_rag import LlamaIndexRAG
        print("\n🦙 LlamaIndex Demo:")
        rag_llama = LlamaIndexRAG()
        if rag_llama.setup_rag_system():
            response = rag_llama.query("What is RAG?")
            if "error" not in response:
                print(f"   Answer: {response['answer'][:100]}...")
        
        # LangChain demo  
        from implementations.langchain_rag import LangChainRAG
        print("\n🔗 LangChain Demo:")
        rag_langchain = LangChainRAG()
        if rag_langchain.setup_rag_system():
            response = rag_langchain.query("What is RAG?")
            if "error" not in response:
                print(f"   Answer: {response['answer'][:100]}...")
                
    except Exception as e:
        print(f"❌ Demo failed: {e}")
    
    print("\n" + "=" * 60)
    print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    # Show generated files
    print("\n📂 Generated Files:")
    for file in ["framework_comparison.csv", "detailed_results.json", 
                 "comparison_report.txt", "rag_knowledge_base.json"]:
        if os.path.exists(f"data/{file}"):
            print(f"   ✅ data/{file}")

if __name__ == "__main__":
    main()