# DocuRAG
### Semantic Document Retrieval & Knowledge Assistant Pipeline

A low-latency semantic document retrieval and Retrieval-Augmented Generation (RAG) pipeline built with **LangChain**, **HuggingFace Embeddings (`BAAI/bge-small-en-v1.5`)**, and **ChromaDB**. Designed to index multi-page technical PDFs and lecture slides, strip structural boilerplate noise, and retrieve grounded, page-cited passages in **~13 ms** per query while rejecting out-of-scope queries via cosine similarity thresholding.

---
# Example
### Query: "What is clustering"
<img width="2302" height="603" alt="image" src="https://github.com/user-attachments/assets/2e8e8537-ac3b-42d5-a055-13944845889a" />

## Key Features

- **Boilerplate-Aware PDF Ingestion:** Parses multi-page PDF documents via `PyPDFLoader` and applies regex-based structural cleaning to strip recurring LaTeX Beamer slide footers and low-information title slides before indexing.
- **Context-Preserving Recursive Chunking:** Splits cleaned documents into `600`-character overlapping chunks (`100`-character overlap) using `RecursiveCharacterTextSplitter` while retaining slide/page label metadata (`page_label`, `source`) for exact citation tracking.
- **Instruction-Tuned Dense Embeddings (`BGE-small`):** Generates L2-normalized 384-dimensional embeddings locally using `BAAI/bge-small-en-v1.5` with asymmetric query instruction prompting (`"Represent this sentence for searching relevant passages: "`).
- **Sub-15ms Cosine Vector Search & Hallucination Guardrails:** Persists normalized vectors in **ChromaDB** (`hnsw:space="cosine"`), achieving **13.3 ms** (`0.0133s`) top-$k$ retrieval across **239 indexed chunks** and enforcing a cosine similarity threshold (`score_threshold=0.55`) to filter out irrelevant matches when topics are absent from the corpus.

---

## Project Structure

```text
DocuRAG/
├── docs/                          # Source PDF corpus (lecture slides & technical manuals)
├── chroma_db/                     # Persisted ChromaDB HNSW cosine vector index
├── docurag.ipynb                  # End-to-end ingestion, embedding, retrieval & benchmark notebook
└── README.md
```

---

## Pipeline Architecture

1. **Document Loading & Regex Sanitization**
   - Iterates over all PDFs in `docs/`, extracts page text and slide metadata, removes recurring header/footer noise via regular expressions, and filters out empty or title-only pages (`len(text) <= 40`).
2. **Overlapping Text Segmentation**
   - Segments cleaned pages into `600`-character chunks with `100`-character overlap (`239` total chunks across the indexed corpus) so mathematical formulations and bullet definitions remain intact across boundaries.
3. **Dense Vector Indexing (`ChromaDB`)**
   - Encodes chunks with `BAAI/bge-small-en-v1.5` (`normalize_embeddings=True`) and stores them in a persistent ChromaDB collection configured for cosine similarity search.
4. **Thresholded Semantic Retrieval**
   - Encodes user queries with the BGE retrieval instruction prefix, retrieves top-$k$ passages ranked by cosine relevance score, and discards low-confidence hits below `0.55` to prevent false-positive context injection.

---

## Retrieval Benchmarks & Sample Output

Evaluated on a technical Machine Learning lecture corpus (`239` indexed chunks):

| Metric | Result |
| :--- | :--- |
| **Embedding Model** | `BAAI/bge-small-en-v1.5` (384-dim, L2-normalized) |
| **Vector Store & Metric** | ChromaDB (`hnsw:space = cosine`) |
| **Chunk Configuration** | `chunk_size = 600`, `chunk_overlap = 100` (`239` chunks) |
| **Top-3 Retrieval Latency** | **13.3 ms** (`0.0133 s`) |
| **Out-of-Scope Rejection** | Cosine `score_threshold = 0.55` |

### Sample Query: *"What is clustering"* (`Latency: 0.0133s`)

| Rank | Cosine Relevance Score | Cited Source | Retrieved Content Summary |
| :---: | :---: | :---: | :--- |
| **1** | **0.915** | **Slide 3** | *What is Clustering?* — Definition of unsupervised clustering and intra-cluster vs. inter-cluster similarity. |
| **2** | **0.862** | **Slide 18** | *Introduction to Hierarchical Clustering* — Agglomerative (bottom-up) vs. divisive (top-down) merging and dendrograms. |
| **3** | **0.818** | **Slide 6** | *Clustering: Objectives and Applications* — Data structure discovery, market/image segmentation, and anomaly detection. |

---

## Quick Start

### 1. Install Dependencies
```bash
pip install langchain-community langchain-text-splitters langchain-huggingface langchain-chroma chromadb sentence-transformers pypdf
```

### 2. Run the Retrieval Pipeline
Place your PDF files inside `docs/` and run `docurag.ipynb`, or execute the standalone pipeline below:

```python
import re, glob, time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Load & sanitize PDFs
footer_pattern = re.compile(r"Mohamed Tharwat, PhD.*?\d+\s*/\s*\d+", re.DOTALL)
docs = []
for pdf_path in sorted(glob.glob("docs/*.pdf")):
    for page in PyPDFLoader(pdf_path).load():
        page.page_content = footer_pattern.sub("", page.page_content).strip()
        if len(page.page_content) > 40:
            docs.append(page)

# 2. Chunk documents
chunks = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100).split_documents(docs)

# 3. Embed & persist in ChromaDB
embedder = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    encode_kwargs={"normalize_embeddings": True},
    query_encode_kwargs={"prompt": "Represent this sentence for searching relevant passages: "}
)
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedder,
    persist_directory="./chroma_db",
    collection_metadata={"hnsw:space": "cosine"}
)

# 4. Query with similarity threshold
start = time.perf_counter()
results = vector_store.similarity_search_with_relevance_scores("What is clustering", k=3, score_threshold=0.55)
print(f"Retrieved {len(results)} chunks in {(time.perf_counter() - start) * 1000:.2f} ms")
for doc, score in results:
    print(f"[Score: {score:.3f} | Slide {doc.metadata.get('page_label')}] {doc.page_content}\n")
```

---

## CV / Resume Entry

```text
DocuRAG                                                                           Nov. 2026
LangChain + ChromaDB + HuggingFace Semantic Retrieval Pipeline
- Engineered a low-latency semantic document retrieval pipeline using BAAI/bge-small-en-v1.5 L2-normalized embeddings and ChromaDB cosine HNSW indexing, achieving 13.3 ms top-k retrieval latency with page-level citations and similarity thresholding to prevent out-of-scope hallucinations.
```
