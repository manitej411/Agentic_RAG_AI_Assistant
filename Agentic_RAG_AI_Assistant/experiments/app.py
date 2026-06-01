from flask import Flask, jsonify, request
from groq import Groq
import os
from dotenv import load_dotenv
load_dotenv() 

app = Flask(__name__)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ai_response(user_message):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
    {"role": "system", "content": "You are an AI assistant that specializes in AI, ML and GenAI topics."},
    {"role": "user", "content": user_message}
]
    )
    return response.choices[0].message.content

@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.get_json()
    user_message = body["message"]
    reply = ai_response(user_message)
    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)