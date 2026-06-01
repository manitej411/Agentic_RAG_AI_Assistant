import os
import time
from flask import Flask, jsonify, request, render_template
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from database import save_message, get_history, save_filename, get_connection

load_dotenv()

app = Flask(__name__)

# ============ LLM ============
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),  # ✅ from .env
    model="llama-3.3-70b-versatile"
)

# ============ Global retriever ============
retriever = None

def build_rag(filepath):
    global retriever
    print("Building RAG pipeline...")
    loader = PyPDFLoader(filepath)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    print("RAG ready! ✅")

# ============ Tools ============
@tool
def rag_tool(question: str) -> str:
    """Use this to answer questions about the uploaded document or resume."""
    if retriever is None:
        return "No document uploaded yet. Please upload a PDF first."
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    return f"Relevant information:\n{context}"

@tool
def calculator(expression: str) -> str:
    """Use this for any math calculation. Input must be a valid math expression like '25 * 4' or '15/100*50000'."""
    try:
        result = eval(expression)
        return str(result)
    except:
        return "Could not calculate"

tools = [rag_tool, calculator]

# ============ Agent ============
agent = create_react_agent(
    model=llm,
    tools=tools,
)

# ============ Routes ============

# Route 0 — Serve HTML page
@app.route("/")
def home():
    return render_template("index.html")

# Route 1 — Upload PDF
@app.route("/upload", methods=["POST"])
def upload():
    try:
        if "pdf" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        file = request.files["pdf"]
        os.makedirs("uploads", exist_ok=True)
        filepath = f"uploads/{file.filename}"
        file.save(filepath)
        save_filename(file.filename)
        build_rag(filepath)
        return jsonify({"message": f"{file.filename} uploaded and processed!"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Route 2 — Chat
# Route 2 — Chat with memory
@app.route("/chat", methods=["POST"])
def chat():
    try:
        body = request.get_json()
        user_message = body["message"]
        session_id = body.get("session_id", "default")

        # save user message to MySQL
        save_message(session_id, "user", user_message)

        # fetch full history from MySQL
        history = get_history(session_id)

        # build messages list with full history
        messages = []
        for msg in history[:-1]:  # all except last (current message)
            messages.append({
                "role": msg["role"],
                "content": msg["message"]
            })

        # add current message
        messages.append({
            "role": "user",
            "content": user_message
        })

        # send full history to agent
        result = agent.invoke({"messages": messages})
        reply = result["messages"][-1].content

        # save reply to MySQL
        save_message(session_id, "assistant", reply)

        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Route 3 — Get chat history
@app.route("/history/<session_id>", methods=["GET"])
def history(session_id):
    try:
        messages = get_history(session_id)
        return jsonify({"history": messages})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
# Route 5 — Get uploaded files list
@app.route("/files", methods=["GET"])
def get_files():
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT filename, uploaded_at FROM uploaded_files ORDER BY uploaded_at DESC")
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        files = [{"filename": row[0], "uploaded_at": str(row[1])} for row in rows]
        return jsonify({"files": files})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Route 6 — Clear history
@app.route("/clear/<session_id>", methods=["DELETE"])
def clear_history(session_id):
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM chat_history WHERE session_id = %s", (session_id,))
        conn.commit()
        cursor.close()
        conn.close()
        return jsonify({"message": "History cleared!"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)