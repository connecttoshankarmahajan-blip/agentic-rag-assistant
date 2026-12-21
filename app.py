import streamlit as st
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

load_dotenv()

# १. पेज सेटअप आणि कस्टम CSS (भारी लूकसाठी)
st.set_page_config(page_title="NexusAI | Agentic RAG", page_icon="✨", layout="wide")

st.markdown("""
<style>
    /* मुख्य बॅकग्राउंड आणि फॉन्ट सुधारणा */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    /* चॅट बबल्सना आधुनिक लूक देणे */
    [data-testid="stChatMessage"] {
        background-color: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 15px;
        padding: 15px;
        margin-bottom: 10px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    /* हेडर ग्रेडियंट टेक्स्ट */
    .gradient-text {
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0;
    }
</style>
""", unsafe_allow_html=True)

# २. आकर्षक हेडर
st.markdown('<p class="gradient-text">✨ NexusAI — Autonomous Research Agent</p>', unsafe_allow_html=True)
st.caption("🚀 Powered by LangGraph Tool-Calling, ChromaDB Vector Search & Gemini")
st.divider()

# ३. डावा साईडबार (Control Panel)
with st.sidebar:
    st.markdown("### 🌐 Knowledge Source")
    url_input = st.text_input(
        "कोणत्याही वेबसाइटची लिंक (URL) द्या:",
        value="https://wikipedia.org"
    )
    st.info("💡 टीप: तुम्ही कोणत्याही Wikipedia आर्टिकल किंवा ब्लॉगची लिंक येथे टाकू शकता.")
    
    if st.button("🗑️ चॅट क्लिअर करा (Clear Chat)", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ४. एजंट सेटअप
@st.cache_resource
def setup_agent(url):
    loader = WebBaseLoader(url)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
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
        content="तू एक प्रोफेशनल AI रिसर्च असिस्टंट आहेस. प्रश्नाचे उत्तर देण्यासाठी आधी 'search_knowledge_base' टूल वापरून माहिती शोध आणि युजरच्या भाषेत (मराठी किंवा इंग्रजी) मुद्देसूद (Bullet points मध्ये) स्पष्ट उत्तर दे."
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

agent = setup_agent(url_input)

# ५. तयार प्रश्न बटणे (Quick Prompts)
st.markdown("**⚡ झटपट प्रश्न विचारा (Quick Prompts):**")
col1, col2, col3 = st.columns(3)
selected_prompt = None
if col1.button("📌 या पेजचा थोडक्यात सारांश सांगा", use_container_width=True):
    selected_prompt = "या वेबसाइटवरील माहितीचा थोडक्यात सारांश मराठीत सांगा."
if col2.button("🔑 मुख्य संकल्पना (Key Concepts)", use_container_width=True):
    selected_prompt = "या पेजवरील सर्वात महत्त्वाच्या ५ संकल्पना कोणत्या आहेत?"
if col3.button("📝 Explain in Simple English", use_container_width=True):
    selected_prompt = "Explain the main topic of this page in simple English bullet points."

# ६. चॅट हिस्ट्री दाखवणे
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    avatar = "🧑‍💻" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ७. प्रश्न हाताळणे आणि एजंटची विचार प्रक्रिया (Thinking Status) दाखवणे
user_query = st.chat_input("तुमचा प्रश्न येथे विचारा...") or selected_prompt

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar="🤖"):
        # एजंटची कृती लाईव्ह दाखवणे
        with st.status("🧠 एजंट विचार करत आहे आणि माहिती शोधत आहे...", expanded=False) as status:
            st.write("🔍 प्रश्नाचे विश्लेषण करत आहे...")
            st.write("📚 Vector Database मधून संदर्भ तपासत आहे...")
            res = agent.invoke({"messages": [HumanMessage(content=user_query)]})
            status.update(label="✅ उत्तर तयार आहे!", state="complete", expanded=False)
            
        output = res["messages"][-1].content
        answer = output[0]["text"] if isinstance(output, list) else output
        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})