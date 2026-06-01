from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
load_dotenv() 

# Step 1 — Load PDF
print("Loading PDF...")
loader = PyPDFLoader("resume.pdf")
documents = loader.load()
print(f"Loaded {len(documents)} pages")

# Step 2 — Split into chunks
print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

# Step 3 — Embeddings + FAISS
print("Creating embeddings... (first time takes 1-2 mins)")
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)
vectorstore = FAISS.from_documents(chunks, embeddings)
print("FAISS ready!")

# Step 4 — Retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# Step 5 — Groq LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

# Step 6 — Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant. 
Answer the question using only the context provided below.
If the answer is not in the context, say 'I don't know'.

Context: {context}"""),
    ("human", "{question}")
])

# Step 7 — RAG chain
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Step 8 — Chat loop
print("\nRAG Chatbot ready! Ask anything about your resume.\n")

while True:
    question = input("You: ")
    if question.lower() == "quit":
        break
    result = rag_chain.invoke(question)
    print(f"\nAI: {result}\n")