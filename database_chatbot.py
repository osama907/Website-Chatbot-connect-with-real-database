# database_chatbot.py
# Author: Osama Ali Shah
# Purpose: Connect to live SQL DB and answer DB-related questions using Gemini.

from langchain_google_genai import GoogleGenerativeAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.agent_toolkits.sql.base import create_sql_agent
from dotenv import load_dotenv
import os
import re
from sqlalchemy import create_engine
from langchain.messages import HumanMessage

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in .env file!")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file!")

# Optional SQLAlchemy engine for debugging/custom queries
engine = create_engine(DATABASE_URL)

# Initialize Gemini model
llm = GoogleGenerativeAI(
    model="gemini-1.5-flash-latest",
    temperature=0.2,
)

# Connect to SQL DB
db = SQLDatabase.from_uri(
    DATABASE_URL,
    include_tables=[
        "calendar", "documents", "expcat",
        "expense", "general_setting", "inccat", "income",
        "stafftype"
    ]
)

# Build toolkit + SQL agent
toolkit = SQLDatabaseToolkit(db=db, llm=llm)
agent_executor = create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    verbose=False,
    return_direct=True,
    handle_parsing_errors=True,
)

# Conceptual keyword patterns
conceptual_keywords = [
    "what is", "define", "meaning of",
    "explain", "term", "work of",
    "job of", "role of"
]

def chat_with_database(question: str) -> str:
    """
    Main function to answer DB-related queries using Gemini.
    If someone asks what this database is about, return "Tailor Management System".
    """

    q = question.strip()
    if not q:
        return "Please enter a question."

    # Greeting response
    greetings_pattern = r"^(hi|hello|hey|how are you|good morning|good afternoon|good evening)$"
    if re.match(greetings_pattern, q.lower()):
        return "Hello! How can I help you with our Tailor Management System?"

    # If conceptual/general question → use Gemini directly
    if any(k in q.lower() for k in conceptual_keywords):
        try:
            prompt = (
                "You are 'Alexa', an intelligent assistant for a Tailor Management System. "
                "Provide a clear, short explanation related to tailoring. "
                "Answer the user's question below:\n\n"
                f"Question: {q}"
            )

            gen = llm.invoke(prompt)
            return gen.strip()

        except Exception:
            return "I couldn't explain that term."

    # Otherwise → SQL agent for answering DB-based questions
    try:
        response = agent_executor.invoke({"input": q})

        if isinstance(response, dict) and "output" in response:
            text = response["output"]
        else:
            text = str(response)

        # Normalize possible LLM error outputs
        if any(phrase in text.lower() for phrase in
               ["i don't know", "no table", "could not parse", "error"]):
            return "I don't know based on the database data."

        return text.strip()

    except Exception:
        return "I don't know based on the database data."
