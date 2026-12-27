\# AI-Powered Local Document Assistant



\## Project Overview



An AI-powered document question-answering assistant that runs locally on a computer. It uses Retrieval-Augmented Generation (RAG) to answer questions from a PDF document and provides source page references for its answers.



The project uses an open-source language model through Ollama, allowing users to query documents without relying on paid AI APIs or cloud-based language models.



\## Features



\- Runs locally using Ollama.

\- Uses Qwen 2.5 (1.5B) for answer generation.

\- Extracts and processes PDF documents.

\- Splits document content into searchable text chunks.

\- Generates semantic embeddings using Sentence Transformers.

\- Retrieves relevant passages using semantic similarity.

\- Provides answers grounded in retrieved document content.

\- Displays source page references.

\- Supports questions about specific subjects and syllabus units.



\## Technologies Used



\- Python

\- Ollama

\- Qwen 2.5 (1.5B)

\- Sentence Transformers

\- all-MiniLM-L6-v2

\- PyTorch

\- NumPy

\- scikit-learn

\- pypdf

\- psutil



\## Project Structure



```text

AI-Document-Assistant/

│

├── data/

│   ├── curriculum.pdf

│   ├── document\_chunks.json

│   └── document\_embeddings.npy

│

├── src/

│   ├── ask\_question.py

│   ├── process\_document.py

│   ├── build\_embeddings.py

│   ├── search\_document.py

│   └── evaluate.py

│

├── evaluation/

├── results/

├── requirements.txt

└── README.md

```



\## Requirements



\- Python 3.14



