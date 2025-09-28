
# RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from documents using AI. It can be run locally or via Docker.

---

## Features
- Answer questions using context from uploaded documents.
- Reranks retrieved documents for better accuracy.
- Easy deployment with Docker.

---

## Installation

1. **Clone the repository:**


git clone https://github.com/SwathiiBhat/RAG_CHATBOT.git
cd rag-chatbot


2. **Install Python dependencies:**

pip install -r requirements.txt


3. **Set up environment variables (if any):**


# Example: create a .env file
API_URL="http://localhost:5000"


---

## Usage

### Run Locally


python frontend.py
```

* Open the app in your browser (usually `http://localhost:8501` if using Streamlit).
* Ask questions to the chatbot and see answers with source documents.

### Run with Docker

1. **Build Docker image:**


docker build -t padyana19/rag-chatbot:latest .


2. **Run the container:**


docker run -p 5000:5000 padyana19/rag-chatbot:latest


* Access the chatbot at `http://localhost:5000`.



## Security Notes

* **Do not commit API keys or sensitive credentials** to the repository.
* If using user data, make sure it’s handled securely and not logged publicly.
* Always use secure connections (HTTPS) in production.





