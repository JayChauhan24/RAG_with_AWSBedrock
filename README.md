# Multi-Model RAG Document Intelligence Platform using Amazon Bedrock

An end-to-end Retrieval-Augmented Generation (RAG) application that enables users to perform localized document intelligence and semantic search across multiple PDF files. Built using **Streamlit**, **LangChain**, and **FAISS**, this platform integrates directly with **AWS Amazon Bedrock** to provide side-by-side performance benchmarking between enterprise foundation models, specifically **Anthropic Claude** and **Meta Llama 2**.

---

## 🏗️ Architecture Overview

The system processes local document knowledge and routes contextual payloads through a deterministic pipeline:

1. **Data Ingestion:** Raw PDF files are extracted from a local directory and systematically chunked using dynamic sliding-window configurations.
2. **Vector Space Generation:** Chunks are mapped into high-dimensional vector embeddings using the **Amazon Titan Text Embeddings** model.
3. **Vector Store Invalidation:** Dense vector matrices are indexed locally using a **FAISS** database for ultra-low-latency similarity lookup.
4. **Contextual Query Routing:** User prompts extract the top-k most relevant context vectors from FAISS, formatting them into an orchestrated prompt template using LangChain Expression Language (LCEL).
5. **Multi-Model Generation:** Payloads are dispatched concurrently to **Meta Llama 2** or **Anthropic Claude** via Bedrock runtime endpoints to evaluate reasoning and response synthesis.

---

## 🛠️ Tech Stack & Dependencies

* **Language:** Python
* **UI Framework:** Streamlit
* **AI Orchestration:** LangChain Core, LangChain AWS (Modern LCEL Architecture)
* **Vector Database:** FAISS (Facebook AI Similarity Search)
* **Cloud Infrastructure:** AWS Boto3 SDK (Amazon Bedrock Runtime)
* **Foundation Models:** * `amazon.titan-embed-text-v1` (Embeddings)
  * `meta.llama2-70b-chat-v1` (Generation)
  * `ai21.js-mid-v1` / Anthropic Suite (Generation/Reasoning)

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python installed, alongside an active AWS Account with model access granted for **Titan Embeddings**, **Llama 2**, and **Claude** models inside the Amazon Bedrock console.

### 2. Installation & Environment Setup
Clone the repository and set up a clean Python virtual environment:

```powershell
# Clone the repository
git clone [https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git)
cd YOUR_REPOSITORY_NAME

# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
If you don't have a requirements.txt file yet, the primary packages installed are:

PowerShell
pip install streamlit boto3 numpy langchain-aws langchain-text-splitters langchain-community pypdf faiss-cpu
3. AWS Authentication Config
Before running the application, configure your localized environment with your AWS credentials using the AWS CLI:

PowerShell
aws configure
Provide your AWS Access Key ID, AWS Secret Access Key, and set your default region to us-east-1 (or whichever region holds your Bedrock model access allocations).

4. Running the Project
Create a folder named Data in the root directory of the project and drop your PDF documents inside it.

Spin up the Streamlit server:

PowerShell
streamlit run app.py
📂 Repository Structure
Plaintext
├── Data/                             # Local directory for source PDF documents
├── faiss_index/                      # Persisted local vector store binaries
│   ├── index.faiss
│   └── index.pkl
├── app.py                            # Core Streamlit application & LCEL Pipeline
├── README.md                         # Project documentation
└── requirements.txt                  # Application package dependencies
💡 Engineering Insights & Benchmarking
Deterministic Orchestration: Built completely on top of modern LangChain Expression Language (LCEL) using primitive pipes (|), removing legacy, opaque abstraction wrappers for higher execution throughput.

Unified API Framework: Sidesteps managing fragmented infrastructure frameworks by consolidating both open-weights and closed-source enterprise models through a single managed infrastructure endpoint (Amazon Bedrock).

Local Latency Optimization: Localizing vector matrices inside a flat-file FAISS data framework eliminates network calling overhead during the vector search phase, isolating latency metrics entirely to the generation endpoints.


This gets you the exact same result instantly without relying on the broken download tool. Let me know if you
