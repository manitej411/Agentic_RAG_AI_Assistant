from langchain_groq import ChatGroq
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import os
from dotenv import load_dotenv
load_dotenv() 

# LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

# Memory store
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# Prompt with memory
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an AI assistant specialising in AI, ML and GenAI."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# Chain with memory
chain = prompt | llm

conversation = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

# Chat loop
print("Chatbot ready! Type 'quit' to exit\n")

while True:
    user_input = input("You: ")
    
    if user_input.lower() == "quit":
        break
    
    response = conversation.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": "manitej"}}
    )
    print(f"AI: {response.content}\n")