🤖 Autonomous Web-Research & Agentic RAG Assistant

An intelligent, autonomous Agentic Retrieval-Augmented Generation (RAG) web application built with LangGraph, Google Gemini, ChromaDB, and Streamlit. Unlike traditional linear RAG pipelines, this agent dynamically reasons about user queries and decides whether to respond directly or invoke a custom web-knowledge retrieval tool.
🔗 Live Demo: [https://agentic-rag-assistant-o79fxxj9auuvhl6gliwuzh.streamlit.app/#autonomous-web-research-ai-agent]

✨ Key Features

• Autonomous Tool-Calling (LangGraph): Uses a cyclic StateGraph with conditional edges (tools_condition) to decide when to query the vector database vs. when to answer directly.
• Dynamic Web Ingestion: Users can input any live URL (e.g., Wikipedia articles, documentation) via the sidebar to scrape, chunk, and index fresh knowledge on the fly.
• Semantic Vector Search: Splits text using RecursiveCharacterTextSplitter (1000-char chunks with 200-char overlap) and generates dense vector representations using Gemini Embeddings (gemini-embedding-001) stored in ChromaDB.
• Multilingual Support: Understands queries and provides clear, context-grounded responses in both English and Marathi.
• Production Security: Implements .env and .gitignore locally and Streamlit Cloud Secrets management in production to protect API credentials.

🏗️ System Architecture

Show Code
Download diagram SVG

🛠️ Tech Stack

• Orchestration & Agents: LangGraph, LangChain
• LLM & Embeddings: Google Gemini API (gemini-3.5-flash-lite, gemini-embedding-001)
• Vector Database: ChromaDB
• Web Scraping & Parsing: BeautifulSoup4, WebBaseLoader
• Frontend UI: Streamlit
• Language: Python 3.11+

📂 Project Structure

Show Code
Download diagram SVG

🚀 Local Setup & Installation

1. Clone the repository:bash
   git clone https://github.com/connecttoshankarmahajan-blip/agentic-rag-assistant.git
   cd agentic-rag-assistant
   Use code with caution.
2. Install dependencies:bash
   pip install -r requirements.txt
   Use code with caution.
3. Configure environment variables:
   Create a .env file in the root directory and add your Google Gemini API key:env
   GOOGLE_API_KEY="your_google_gemini_api_key_here"
   Use code with caution.
4. Run the Streamlit application:bash
   python -m streamlit run app.py
   Use code with caution.

👨‍💻 Author

Shankar Mahajan
B.Sc. Computer Science Graduate | AI & Python Developer
• GitHub: @connecttoshankarmahajan-blip
