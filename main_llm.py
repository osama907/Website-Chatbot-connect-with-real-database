# main_llm.py
# Author: Osama Ali Shah
# Purpose: Unified router (database + website) chatbot.

from dotenv import load_dotenv
import re
from chatbot_website_rag_fixed import get_website_answer
from database_chatbot import chat_with_database

load_dotenv()

# --- Keyword-based routing setup ---
DB_KEYWORDS = {
    "customer", "customers", "order", "orders", "tailor", "tailors", "staff", "stafftype",
    "income", "expense", "salary", "measurement", "billing", "payment", "invoice", "attendance","Security","counter",
    "id", "phone", "email", "company", "registration", "service", "services", "manager", "designer"
}

WEBSITE_KEYWORDS = {
    "langchain", "chain", "chains", "memory", "callbacks", "prompt", "embedding", "retriever",
    "faiss", "gemini", "documentation", "llm", "agent", "context", "token", "model"
}


def detect_source(question: str) -> str:
    q_lower = question.lower()
    tokens = set(re.findall(r"\w+", q_lower))

    if tokens & DB_KEYWORDS:
        return "database"   # ✅ database always wins
    if tokens & WEBSITE_KEYWORDS:
        return "website"
    return "website"


def chat_with_alexa(question: str) -> str:
    q = question.strip()
    if not q:
        return "Please type a question."

    if re.match(r"^(hi|hello|hey|how are you|good morning|good afternoon|good evening)$", q.lower()):
        return "Hi! How may I help you with the Tailor Management System or the LangChain documentation?"

    source = detect_source(q)

    try:
        if source == "database":
            return chat_with_database(q)
        else:
            return get_website_answer(q)
    except Exception as e:
        print(f"[Error]: {e}")
        return "Something went wrong while processing your request."


if __name__ == "__main__":
    print("\n🤖 Alexa Combined Chatbot (Website + Database). Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break
        print("Alexa:", chat_with_alexa(user_input), "\n")
