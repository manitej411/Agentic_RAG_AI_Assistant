import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from duckduckgo_search import DDGS

load_dotenv()

# LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

# ============ TOOL 1 — RAG (answers from PDF) ============
print("Loading PDF and building RAG...")
loader = PyPDFLoader("resume.pdf")
documents = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
print("RAG ready! ✅")

@tool
def rag_tool(question: str) -> str:
    """Use this tool to answer questions about the person's resume or uploaded document."""
    
    docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in docs)

    return f"Relevant information from document:\n{context}"

# ============ TOOL 2 — Calculator ============
@tool
def calculator(expression: str) -> str:
    """Use this for any math calculation. Input must be a valid math expression like '25 * 4' or '15/100*50000'."""
    try:
        result = eval(expression)
        return str(result)
    except:
        return "Could not calculate"

# ============ All tools ============
tools = [rag_tool, calculator]

# ============ Create agent ============
agent = create_agent(
    model=llm,
    tools=tools,
)

# ============ Chat loop ============
print("\nAgent ready! Ask me anything.\n")

while True:
    question = input("You: ")
    if question.lower() == "quit":
        break
    result = agent.invoke({
        "messages": [{"role": "user", "content": question}]
    })
    print(f"\nAgent: {result['messages'][-1].content}\n")