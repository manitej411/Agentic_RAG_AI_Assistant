from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
load_dotenv() 

# LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

# Output parser — converts AI response to plain string
parser = StrOutputParser()

# ✅ Dynamic prompt — user controls the instruction
dynamic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant."),
    ("human", "{instruction} about this topic: {topic}")
])

chain = dynamic_prompt | llm | parser

while True:
    topic = input("\nEnter topic (or 'quit'): ")
    if topic.lower() == "quit":
        break
    
    instruction = input("How do you want it explained?: ")
    
    result = chain.invoke({
        "topic": topic,
        "instruction": instruction
    })
    
    print("\nAI:\n")
    print(result)