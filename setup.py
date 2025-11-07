from setuptools import setup, find_packages

setup(
    name="rag-comparison-project",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "llama-index>=0.10.0",
        "langchain>=0.1.0", 
        "haystack-ai>=1.21.0",
        "sentence-transformers>=2.2.2",
        "faiss-cpu>=1.7.4",
        "pandas>=1.5.0",
        "numpy>=1.21.0",
        "rouge-score>=0.1.2",
        "nltk>=3.8.0",
        "torch>=2.0.0"
    ],
    python_requires=">=3.8",
)