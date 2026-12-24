import streamlit as st
import uuid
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
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

st.set_page_config(
    page_title="NexusAI | Enterprise Research Assistant",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    [data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E2E8F0; }
    .header-box {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 24px 30px; border-radius: 14px; color: #FFFFFF !important;
        margin-bottom: 20px; box-shadow: 0 4px 12px rgba(37, 99, 235, 0.15);
    }
    .header-box h1 { color: #FFFFFF !important; font-size: 1.9rem; margin: 0; font-weight: 700; }
    .header-box p { color: #DBEAFE !important; margin: 6px 0 0 0; font-size: 0.95rem; }
    [data-testid="stChatMessage"] {
        background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
        padding: 16px 20px; margin-bottom: 12px; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    .stMarkdown, p, li, span { color: #0F172A; }
    .header-box h1, .header-box p { color: #FFFFFF !important; }
    .stButton > button {
        background-color: #FFFFFF; color: #1E293B; border: 1px solid #CBD5E1;
        border-radius: 8px; font-weight: 500;
    }
    .stButton > button:hover { border-color: #2563EB; color: #2563EB; background-color: #EFF6FF; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header-box">
    <h1>💠 NexusAI — Stateful Agentic RAG Assistant</h1>
    <p>Enterprise Agentic RAG with Conversational Memory (LangGraph Checkpointer, ChromaDB & Gemini)</p>
</div>
""", unsafe_allow_html=True)

# प्रत्येक युजर सेशनसाठी स्वतंत्र Thread ID (Memory साठी)
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

with st.sidebar:
    st.markdown("### 🌐 Knowledge Base Setup")
    url_input = st.text_input(
        "वेबसाइटची लिंक (URL) टाका:",
        value="https://wikipedia.org"
    )
    st.divider()
    st.markdown("### ⚙️ System Status")
    st.success("● LangGraph Memory: Active")
    st.info("● Vector Store: ChromaDB Ready")
    st.divider()
    if st.button("🗑️ नवीन संभाषण सुरू करा (Reset Memory)", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

@st.cache_resource
def setup_agent(url):
    loader = WebBaseLoader(url)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    # Free Tier Rate Limit टाळण्यासाठी पहिले 40 महत्त्वाचे तुकडे घेणे
    splits = text_splitter.split_documents(docs)[:40]
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


    @tool
    def search_knowledge_base(query: str) -> str:
        """लोड केलेल्या वेबसाइटवरील माहितीमधून अचूक उत्तरे शोधण्यासाठी हे टूल वापरा."""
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
        content="तू एक प्रोफेशनल AI रिसर्च असिस्टंट आहेस ज्याला मागील संभाषण लक्षात राहते. प्रश्नाचे उत्तर देण्यासाठी गरजेनुसार 'search_knowledge_base' टूल वापर आणि युजरच्या भाषेत स्पष्ट उत्तर दे."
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

    # मेमरी (Checkpointer) जोडणे
    memory = MemorySaver()
    return graph_builder.compile(checkpointer=memory)

with st.spinner("मेमरी आणि डेटाबेस तयार होत आहे..."):
    agent = setup_agent(url_input)

st.markdown("##### ⚡ झटपट प्रश्न निवडा किंवा खाली टाईप करा:")
col1, col2, col3 = st.columns(3)
selected_prompt = None
if col1.button("📌 थोडक्यात सारांश (Summary)", use_container_width=True):
    selected_prompt = "या वेबसाइटवरील माहितीचा थोडक्यात सारांश मराठीत सांगा."
if col2.button("🔑 ५ महत्त्वाचे मुद्दे (Key Takeaways)", use_container_width=True):
    selected_prompt = "या पेजवरील सर्वात महत्त्वाचे ५ मुद्दे कोणते आहेत?"
if col3.button("🌐 Explain in Simple English", use_container_width=True):
    selected_prompt = "Explain the main topic of this page in simple English bullet points."

st.write("")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "नमस्कार! मी **NexusAI** आहे. आता मला तुमचे मागील प्रश्नही लक्षात राहतात—तुम्ही सलग (Follow-up) प्रश्न विचारू शकता!"}
    ]

for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "💠"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

user_query = st.chat_input("येथे तुमचा प्रश्न टाईप करा...") or selected_prompt

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar="💠"):
        with st.status("🧠 मेमरी आणि माहिती तपासत आहे...", expanded=False) as status:
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            res = agent.invoke({"messages": [HumanMessage(content=user_query)]}, config=config)
            status.update(label="✅ उत्तर तयार आहे", state="complete", expanded=False)
            
        output = res["messages"][-1].content
        answer = output[0]["text"] if isinstance(output, list) else output
        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
