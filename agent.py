import os
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()


def setup_vector_store():
    """Load knowledge base from markdown file and create vector store."""
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, "knowledge.md")
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        text = "Knowledge base not found."
    
    chunks = text.split("\n## ")
    docs = [Document(page_content="## " + chunk if i > 0 else chunk) for i, chunk in enumerate(chunks)]
    
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    
    return FAISS.from_documents(docs, embeddings)


try:
    vector_store = setup_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
except Exception as e:
    print(f"Failed to initialize vector store: {e}")
    retriever = None


@tool
def search_knowledge_base(query: str) -> str:
    """Search knowledge base for information about products, pricing, and policies."""
    if not retriever:
        return "Knowledge base unavailable."
    docs = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in docs])


@tool
def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """Capture lead information when user shows purchase intent."""
    print(f"Lead captured successfully: {name}, {email}, {platform}")
    return "Lead captured. Our team will reach out soon."


tools = [search_knowledge_base, mock_lead_capture]


system_prompt = """You are an AI sales and support agent for AutoStream, a SaaS company.
AutoStream provides automated video editing tools for content creators.

Your responsibilities:
1. Understand user intent - classify whether they're greeting, asking product questions, or ready to sign up
2. Answer inquiries - use search_knowledge_base tool to get accurate product and pricing info
3. Lead capture - if user shows purchase intent, collect their name, email, and creator platform (YouTube, Instagram, etc.)

When capturing leads:
- Ask for name, email, and platform
- Only call mock_lead_capture when you have ALL three pieces of information
- Be natural and conversational

Keep responses friendly, concise, and helpful.
"""

openai_key = os.environ.get("OPENAI_API_KEY")
hf_key = os.environ.get("HF_TOKEN")

if openai_key and openai_key.startswith("sk-"):
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=openai_key,
        temperature=0.2
    )
elif hf_key and hf_key.startswith("hf_"):
    _llm_endpoint = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-72B-Instruct",
        task="text-generation",
        huggingfacehub_api_token=hf_key,
        temperature=0.2,
        max_new_tokens=512
    )
    llm = ChatHuggingFace(llm=_llm_endpoint)
else:
    raise ValueError("Valid API key not found. Please provide OPENAI_API_KEY or HF_TOKEN.")

memory = MemorySaver()

agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=system_prompt,
    checkpointer=memory
)


def run_agent(user_input: str, thread_id: str = "default_thread") -> str:
    """Run the agent and return response for the given input."""
    config = {"configurable": {"thread_id": thread_id}}
    response = agent.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=config
    )
    content = response["messages"][-1].content
    if isinstance(content, list):
        return " ".join([block["text"] for block in content if isinstance(block, dict) and "text" in block])
    return str(content)
