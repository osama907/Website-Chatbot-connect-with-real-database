# chatbot_website_rag_fixed_gemini.py
# Author: Osama Ali Shah
# Purpose: Build FAISS retriever from website content with Gemini LLM

from dotenv import load_dotenv
import requests, time
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from langchain_google_genai import GoogleGenerativeAI
from langchain.messages import HumanMessage

load_dotenv()

# ------------------------------
# 🔗 1. Website URL
# ------------------------------
WEBSITE_URL = "http://docs.langchain.com/?_gl=1*v501k6*_gcl_au*MTI0NDY3NDQyNi4xNzYyMTU0NzAy*_ga*MzU2MzQ2ODU2LjE3NjIzMjY0MzQ.*_ga_47WX3HKKY2*czE3NjIzMjY0MzMkbzEkZzEkdDE3NjIzMjY2MDMkajYwJGwwJGgw"


# ------------------------------
# 🕷️ 2. Website Crawler
# ------------------------------
def crawl_website(start_url: str, max_pages: int = 5):
    visited, to_visit, all_docs = set(), [start_url], []
    domain = urlparse(start_url).netloc

    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")

            # remove useless tags
            for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
                tag.decompose()

            text = " ".join(line.strip() for line in soup.get_text().splitlines() if line.strip())
            if len(text.split()) > 50:
                all_docs.append(Document(page_content=text, metadata={"url": url}))
            visited.add(url)

            for a in soup.find_all("a", href=True):
                link = urljoin(url, a["href"])
                if (
                    urlparse(link).netloc == domain
                    and link.startswith(start_url)
                    and link not in visited
                    and "#" not in link
                ):
                    to_visit.append(link)

            time.sleep(0.4)

        except Exception as e:
            print(f"[Skip] {url} due to {e}")

    return all_docs


# ------------------------------
# 🧠 3. Build FAISS Retriever
# ------------------------------
def build_retriever():
    print(f"🌐 Crawling {WEBSITE_URL} ...")
    docs = crawl_website(WEBSITE_URL, max_pages=5)
    print(f"✅ Crawled {len(docs)} pages.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    return retriever


# ------------------------------
# 🤖 4. Gemini LLM
# ------------------------------
retriever = build_retriever()

llm = GoogleGenerativeAI(
    model="gemini-1.5-flash-latest",
    temperature=0.2,
)


# ------------------------------
# 💬 5. Get Answer from Website
# ------------------------------
def get_website_answer(question: str) -> str:
    try:
        docs = retriever.invoke(question)
        if not docs:
            return "I couldn’t find relevant information on the website."

        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = f"""
You are an intelligent assistant. Use ONLY the website content below to answer the question.

-------------------------
Website Content:
{context}
-------------------------

Question: {question}
Provide a clear, correct answer based strictly on the website information.
"""

        response = llm.invoke(prompt)
        return response.strip()

    except Exception as e:
        print(f"[Error]: {e}")
        return "Something went wrong while processing website data."
