import os
import sys
import json
import pandas as pd
from typing import List, Dict, Any
import time

class RAGEvaluator:
    def __init__(self, data_path: str = "data"):
        self.data_path = data_path
        self.qa_pairs = self.load_qa_pairs()
        
    def load_qa_pairs(self) -> List[Dict]:
        """Load evaluation QA pairs"""
        qa_file = os.path.join(self.data_path, "rag_qa_evaluation.json")
        try:
            with open(qa_file, "r") as f:
                return json.load(f)
        except:
            print("Using sample QA pairs")
            return [
                {
                    "question": "What is RAG?",
                    "ground_truth": "Retrieval-Augmented Generation combines retrieval and generation.",
                    "category": "fundamentals",
                    "difficulty": "easy"
                },
                {
                    "question": "Explain Traditional RAG architecture",
                    "ground_truth": "Traditional RAG has retriever and generator components.",
                    "category": "architectures", 
                    "difficulty": "medium"
                },
                {
                    "question": "What tools implement RAG?",
                    "ground_truth": "LlamaIndex, LangChain, and Haystack are RAG tools.",
                    "category": "tools",
                    "difficulty": "easy"
                }
            ]
    
    def evaluate_framework(self, framework_name: str, framework) -> Dict[str, Any]:
        """Evaluate a single framework"""
        print(f"\n🧪 Evaluating {framework_name}...")
        
        if not self.qa_pairs:
            return {"error": "No QA pairs available"}
        
        results = []
        total_questions = len(self.qa_pairs)
        
        for i, qa_pair in enumerate(self.qa_pairs):
            print(f"  Question {i+1}/{total_questions}: {qa_pair['question'][:50]}...")
            
            try:
                start_time = time.time()
                response = framework.query(qa_pair["question"])
                query_time = time.time() - start_time
                
                if "error" not in response:
                    result = {
                        "framework": framework_name,
                        "question": qa_pair["question"],
                        "category": qa_pair.get("category", "unknown"),
                        "difficulty": qa_pair.get("difficulty", "unknown"),
                        "generated_answer": response["answer"],
                        "ground_truth": qa_pair.get("ground_truth", ""),
                        "sources_count": len(response.get("sources", [])),
                        "has_answer": len(response["answer"].strip()) > 0,
                        "answer_length": len(response["answer"]),
                        "query_time": query_time
                    }
                    
                    result["word_count"] = len(response["answer"].split())
                    
                else:
                    result = {
                        "framework": framework_name,
                        "question": qa_pair["question"],
                        "error": response["error"],
                        "has_answer": False,
                        "query_time": query_time
                    }
                    
                results.append(result)
                
            except Exception as e:
                print(f"Error processing question: {e}")
                results.append({
                    "framework": framework_name,
                    "question": qa_pair["question"],
                    "error": str(e),
                    "has_answer": False,
                    "query_time": 0
                })
        
        return self.calculate_metrics(results, framework_name)
    
    def calculate_metrics(self, results: List[Dict], framework_name: str) -> Dict[str, Any]:
        """Calculate evaluation metrics"""
        successful_results = [r for r in results if r.get("has_answer", False)]
        
        if not successful_results:
            return {
                "framework": framework_name,
                "total_questions": len(results),
                "successful_answers": 0,
                "success_rate": 0.0,
                "average_sources": 0.0,
                "average_answer_length": 0.0,
                "average_query_time": 0.0
            }
        
        metrics = {
            "framework": framework_name,
            "total_questions": len(results),
            "successful_answers": len(successful_results),
            "success_rate": len(successful_results) / len(results),
            "average_sources": sum(r.get("sources_count", 0) for r in successful_results) / len(successful_results),
            "average_answer_length": sum(r.get("answer_length", 0) for r in successful_results) / len(successful_results),
            "average_query_time": sum(r.get("query_time", 0) for r in results) / len(results),
            "average_word_count": sum(r.get("word_count", 0) for r in successful_results) / len(successful_results)
        }
        
        return metrics
    
    def compare_frameworks(self):
        """Compare both frameworks"""
        print("🔄 RAG FRAMEWORK COMPARISON")
        print("=" * 60)
        
        all_metrics = []
        detailed_results = []
        
        frameworks_to_test = [
            ("LlamaIndex", "implementations.llama_index_rag", "LlamaIndexRAG"),
            ("LangChain", "implementations.langchain_rag", "LangChainRAG"),
        ]
        
        for name, module_path, class_name in frameworks_to_test:
            try:
                print(f"\n🔧 Testing {name}")
                print("-" * 40)
                
                module = __import__(module_path, fromlist=[class_name])
                framework_class = getattr(module, class_name)
                framework = framework_class()
                
                if framework.setup_rag_system():
                    metrics = self.evaluate_framework(name, framework)
                    all_metrics.append(metrics)
                    
                    # Add sample responses
                    if self.qa_pairs:
                        sample_qa = self.qa_pairs[0]
                        response = framework.query(sample_qa["question"])
                        detailed_results.append({
                            "framework": name,
                            "question": sample_qa["question"],
                            "answer": response.get("answer", "Error"),
                            "sources_count": len(response.get("sources", [])),
                            "success": "error" not in response,
                            "ground_truth": sample_qa.get("ground_truth", "")
                        })
                    
                    print(f"✅ {name} evaluation completed")
                else:
                    print(f"❌ {name} setup failed")
                    
            except Exception as e:
                print(f"❌ {name} error: {e}")
        
        # Save results
        self.save_results(all_metrics, detailed_results)
        return all_metrics, detailed_results
    
    def save_results(self, metrics, detailed_results):
        """Save evaluation results"""
        os.makedirs("data", exist_ok=True)
        
        if metrics:
            df = pd.DataFrame(metrics)
            df.to_csv("data/framework_comparison.csv", index=False)
            print("✅ Saved: data/framework_comparison.csv")
        
        with open("data/detailed_results.json", "w") as f:
            json.dump(detailed_results, f, indent=2)
            print("✅ Saved: data/detailed_results.json")
        
        # Create summary report
        self.create_summary_report(metrics, detailed_results)
    
    def create_summary_report(self, metrics, detailed_results):
        """Create a summary report"""
        report = ["RAG FRAMEWORK COMPARISON REPORT", "=" * 50, ""]
        
        if metrics:
            report.append("📊 PERFORMANCE SUMMARY:")
            report.append("-" * 30)
            for metric in metrics:
                report.append(f"🏷️  {metric['framework']}:")
                report.append(f"   Success Rate: {metric['success_rate']:.1%}")
                report.append(f"   Avg Sources: {metric['average_sources']:.1f}")
                report.append(f"   Avg Answer Length: {metric['average_answer_length']:.0f} chars")
                report.append(f"   Avg Query Time: {metric['average_query_time']:.3f}s")
                report.append("")
        
        if detailed_results:
            report.append("🔍 SAMPLE RESPONSES:")
            report.append("-" * 30)
            for result in detailed_results:
                status = "✅" if result.get("success") else "❌"
                report.append(f"{status} {result['framework']}:")
                report.append(f"   Question: {result['question']}")
                report.append(f"   Answer: {result['answer'][:100]}...")
                report.append(f"   Sources: {result['sources_count']}")
                report.append("")
        
        # Write report to file
        with open("data/comparison_report.txt", "w", encoding='utf-8') as f:
            f.write("\n".join(report))
        print("✅ Saved: data/comparison_report.txt")

def main():
    evaluator = RAGEvaluator()
    
    print("🎯 RAG Framework Evaluation")
    print("=" * 60)
    
    metrics, detailed = evaluator.compare_frameworks()
    
    print("\n" + "=" * 60)
    print("📈 FINAL RESULTS")
    print("=" * 60)
    
    if metrics:
        print("\nPerformance Summary:")
        for metric in metrics:
            print(f"\n{metric['framework']}:")
            print(f"  ✅ Success Rate: {metric['success_rate']:.1%}")
            print(f"  📚 Avg Sources: {metric['average_sources']:.1f}")
            print(f"  📝 Avg Answer Length: {metric['average_answer_length']:.0f} chars")
            print(f"  ⚡ Avg Query Time: {metric['average_query_time']:.3f}s")
    else:
        print("❌ No frameworks were successfully evaluated")
    
    print(f"\n📁 Results saved to data/ directory")

if __name__ == "__main__":
    main()