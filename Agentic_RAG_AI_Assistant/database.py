import mysql.connector
import os
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password=os.getenv("MYSQL_PASSWORD"),
        database="ai_chatbot"
    )

def save_message(session_id, role, message):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO chat_history (session_id, role, message) VALUES (%s, %s, %s)",
        (session_id, role, message)
    )
    conn.commit()
    cursor.close()
    conn.close()

def get_history(session_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT role, message FROM chat_history WHERE session_id = %s ORDER BY timestamp",
        (session_id,)
    )
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return [{"role": row[0], "message": row[1]} for row in rows]

def save_filename(filename):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO uploaded_files (filename) VALUES (%s)",
        (filename,)
    )
    conn.commit()
    cursor.close()
    conn.close()
    
def get_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password=os.getenv("MYSQL_PASSWORD"),
        database="ai_chatbot"
    )