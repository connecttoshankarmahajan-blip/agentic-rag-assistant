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

# १. पेज कॉन्फिगरेशन
st.set_page_config(
    page_title="NexusAI | Intelligent Research Workspace",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# २. प्रीमियम SaaS CSS डिझाइन
st.markdown("""
<style>
    @import url('https://googleapis.com');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* मुख्य बॅकग्राउंड */
    .stApp {
        background-color: #F1F5F9;
        color: #0F172A;
    }

    /* साईडबार स्टायलिंग */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
        padding-top: 1rem;
    }

    /* मुख्य प्रीमियम हेडर कार्ड */
    .hero-card {
        background: linear-gradient(120deg, #1E1B4B 0%, #312E81 50%, #2563EB 100%);
        padding: 28px 32px;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 8px 0;
        color: #FFFFFF !important;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #CBD5E1 !important;
        margin: 0 0 16px 0;
    }
    .badge-container {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
    }
    .tech-badge {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(6px);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 500;
        color: #F8FAFC !important;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    /* चॅट मेसेज कार्ड्स */
    [data-testid="stChatMessage"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 14px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }

    /* सर्व मजकूर स्पष्ट ठेवणे */
    .stMarkdown, p, li, label {
        color: #1E293B;
        line-height: 1.6;
    }

    /* Quick Prompt बटन्सना प्रीमियम कार्ड लूक */
    .stButton > button {
        background-color: #FFFFFF;
        color: #1E293B;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        padding: 10px 16px;
        font-weight: 500;
        font-size: 0.9rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        border-color: #2563EB;
        color: #2563EB;
        background-color: #EFF6FF;
        transform: translateY(-1px);
        box-shadow: 0 4px 10px rgba(37, 99, 235, 0.12);
    }

    /* चॅट इनपुट बॉक्स */
    [data-testid="stChatInput"] {
        border-radius: 12px;
        border: 1px solid #CBD5E1;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
</style>
""", unsafe_allow_html=True)

# ३. प्रीमियम हेडर बॅनर
st.markdown("""
<div class="hero-card">
    <div class="hero-title">💠 NexusAI Research Workspace</div>
    <div class="hero-subtitle">Autonomous Web-Intelligence & Stateful Agentic RAG Assistant</div>
    <div class="badge-container">
        <span class="tech-badge">⚡ LangGraph Agent</span>
        <span class="tech-badge">🧠 Conversational Memory</span>
        <span class="tech-badge">🔍 ChromaDB Vector Search</span>
        <span class="tech-badge">🌐 मराठी / English Support</span>
    </div>
</div>
""", unsafe_allow_html=True)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# ४. साईडबार कंट्रोल पॅनेल
with st.sidebar:
    st.markdown("## ⚙️ Workspace Controls")
    st.caption("तुमचा रिसर्च डेटा आणि भाषा येथून नियंत्रित करा.")
    
    url_input = st.text_input(
        "🔗 वेबसाइट लिंक (Knowledge Source):",
        value="https://wikipedia.org"
    )
    
    st.write("")
    lang_choice = st.radio(
        "🗣️ उत्तराची भाषा (Response Language):",
        ["Auto (प्रश्नाच्या भाषेत)", "मराठी (Marathi)", "English"],
        index=0
    )
    
    st.divider()
    st.markdown("### 📊 System Health")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Memory", "Active", "Thread")
    col_s2.metric("Chunks", "Top-3", "RAG")
    
    st.divider()
    if st.button("🔄 नवीन चॅट सुरू करा (Reset)", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

# ५. एजंट लॉजिक (Cached)
@st.cache_resource
def setup_agent(url):
    loader = WebBaseLoader(url)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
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
        content="तू एक प्रोफेशनल AI रिसर्च असिस्टंट आहेस ज्याला मागील संभाषण लक्षात राहते. प्रश्नाचे उत्तर देण्यासाठी गरजेनुसार 'search_knowledge_base' टूल वापर आणि मुद्देसूद स्पष्ट उत्तर दे."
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

    memory = MemorySaver()
    return graph_builder.compile(checkpointer=memory)

with st.spinner("🔄 डेटाबेस आणि मेमरी तयार होत आहे..."):
    agent = setup_agent(url_input)

# ६. झटपट प्रश्न (Quick Action Cards)
st.markdown("##### ✨ झटपट कृती (Quick Prompts):")
c1, c2, c3 = st.columns(3)
selected_prompt = None
if c1.button("📌 थोडक्यात सारांश (मराठीत)", use_container_width=True):
    selected_prompt = "या वेबसाइटवरील माहितीचा थोडक्यात सारांश सोप्या मराठीत सांगा."
if c2.button("🔑 ५ महत्त्वाचे मुद्दे (मराठीत)", use_container_width=True):
    selected_prompt = "या पेजवरील सर्वात महत्त्वाचे ५ मुद्दे मराठीत सांगा."
if c3.button("🌐 Key Concepts (English)", use_container_width=True):
    selected_prompt = "Explain the main concepts of this page in clear English bullet points."

st.write("")

# ७. चॅट हिस्ट्री आणि भाषांतर बटण
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "नमस्कार! मी **NexusAI** आहे. मी वरील लिंकवरील माहिती अभ्यासली आहे. तुम्ही मराठी किंवा इंग्रजीतून कोणताही प्रश्न विचारू शकता!"}
    ]

for idx, msg in enumerate(st.session_state.messages):
    avatar = "🧑‍💻" if msg["role"] == "user" else "💠"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and idx > 0:
            if st.button("🇮🇳 हे उत्तर मराठीत भाषांतरित करा", key=f"tr_{idx}"):
                selected_prompt = f"कृपया खालील मजकुराचे सोप्या आणि स्पष्ट मराठीत भाषांतर करा:\n\n{msg['content']}"

# ८. इनपुट आणि रिस्पॉन्स
user_query = st.chat_input("येथे तुमचा प्रश्न विचारा...") or selected_prompt

if user_query:
    final_query = user_query
    if "मराठी" in lang_choice and "भाषांतर करा" not in user_query:
        final_query = f"{user_query} (कृपया या प्रश्नाचे उत्तर पूर्णपणे सोप्या आणि स्पष्ट मराठीत द्या.)"
    elif "English" in lang_choice and "भाषांतर करा" not in user_query:
        final_query = f"{user_query} (Please answer strictly in clear English.)"

    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar="💠"):
        with st.status("🧠 एजंट विचार करत आहे आणि संदर्भ शोधत आहे...", expanded=False) as status:
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            res = agent.invoke({"messages": [HumanMessage(content=final_query)]}, config=config)
            status.update(label="✅ उत्तर तयार आहे", state="complete", expanded=False)
            
        output = res["messages"][-1].content
        answer = output[0]["text"] if isinstance(output, list) else output
        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()
