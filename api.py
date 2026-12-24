from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from typing import Annotated, TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# .env मधून API Key लोड करणे
load_dotenv()

# FastAPI ॲप सुरू करणे
app = FastAPI(
    title="NexusAI Agentic RAG API",
    description="Enterprise REST API for Autonomous Web-Research powered by LangGraph & Gemini",
    version="1.0.0"
)

# कोणत्याही फ्रंटएंड (React/HTML) वरून API कॉल करता यावा म्हणून CORS परवानगी
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# डेटा फॉरमॅट ठरवणे (Pydantic Validation)
class QueryRequest(BaseModel):
    question: str
    url: str = "https://wikipedia.org"

class QueryResponse(BaseModel):
    question: str
    answer: str
    source_url: str

# Agentic RAG तयार करणारे मुख्य फंक्शन
def create_agent(url: str):
    loader = WebBaseLoader(url)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    splits = text_splitter.split_documents(docs)[:40]
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    @tool
    def search_knowledge_base(query: str) -> str:
        """वेबसाइटवरील माहितीमधून अचूक उत्तरे शोधण्यासाठी हे टूल वापरा."""
        relevant_docs = retriever.invoke(query)
        if not relevant_docs:
            return "माहिती सापडली नाही."
        return "\n\n".join([doc.page_content for doc in relevant_docs])

    tools = [search_knowledge_base]
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    class AgentState(TypedDict):
        messages: Annotated[list, add_messages]

    system_prompt = SystemMessage(
        content="तू एक प्रोफेशनल AI API असिस्टंट आहेस. प्रश्नाचे उत्तर देण्यासाठी 'search_knowledge_base' टूल वापरून स्पष्ट आणि मुद्देसूद उत्तर दे."
    )

    def assistant_node(state: AgentState):
        messages = [system_prompt] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("assistant", assistant_node)
    graph_builder.add_node("tools", ToolNode(tools))
    graph_builder.add_edge(START, "assistant")
    graph_builder.add_conditional_edges("assistant", tools_condition)
    graph_builder.add_edge("tools", "assistant")

    return graph_builder.compile()

# API Endpoints
@app.get("/")
def home():
    return {"status": "Online", "message": "NexusAI Agentic RAG API is live!"}

@app.post("/ask", response_model=QueryResponse)
def ask_agent(request: QueryRequest):
    try:
        agent = create_agent(request.url)
        res = agent.invoke({"messages": [HumanMessage(content=request.question)]})
        output = res["messages"][-1].content
        final_answer = output[0]["text"] if isinstance(output, list) else output
        
        return QueryResponse(
            question=request.question,
            answer=final_answer,
            source_url=request.url
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
