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

# .env मधून सुरक्षितरीत्या API Key लोड करणे
load_dotenv()

st.set_page_config(page_title="Agentic RAG Assistant", page_icon="🤖")
st.title("🤖 Autonomous Web-Research AI Agent")
st.caption("Powered by LangGraph, ChromaDB & Gemini")

# डाव्या बाजूला (Sidebar) URL टाकण्यासाठी जागा
with st.sidebar:
    st.header("🌐 Knowledge Source")
    url_input = st.text_input(
        "वेबसाइटची लिंक (URL) टाका:",
        value="https://wikipedia.org"
    )
    load_btn = st.button("डेटा लोड करा (Load Knowledge)")

# वेबसाइटचा डेटा Vector Database मध्ये सेव्ह करणे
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
        content="तू एक हुशार AI रिसर्च असिस्टंट आहेस. प्रश्नाचे उत्तर देण्यासाठी आधी 'search_knowledge_base' टूल वापरून माहिती शोध आणि युजरच्या भाषेत (मराठी किंवा इंग्रजी) स्पष्ट उत्तर दे."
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

with st.spinner("वेबसाइट वाचून AI एजंट तयार होत आहे..."):
    agent = setup_agent(url_input)

# चॅट हिस्ट्री सांभाळणे
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# युजरचा प्रश्न घेणे आणि उत्तर देणे
if prompt := st.chat_input("तुमचा प्रश्न येथे विचारा..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("विचार करत आहे आणि माहिती शोधत आहे..."):
            res = agent.invoke({"messages": [HumanMessage(content=prompt)]})
            output = res["messages"][-1].content
            answer = output[0]["text"] if isinstance(output, list) else output
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
