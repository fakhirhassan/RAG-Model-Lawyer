# query_data.py
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
You are a helpful assistant for analyzing long legal documents.

Answer the question based only on the following context (which may include multiple excerpts):

{context}

---

Answer the question based on the above context: {question}
"""

def load_chroma():
    """Load Chroma DB"""
    embedding_function = OpenAIEmbeddings()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
    return db

def search_db(query_text: str, k: int = 5, min_relevance: float = 0.5):
    """
    Search query against Chroma DB and return response.
    Returns top-k (default 5) most relevant chunks.
    """
    db = load_chroma()
    results = db.similarity_search_with_relevance_scores(query_text, k=k)

    if len(results) == 0:
        return {"response": "I couldn't find any related information.", "sources": []}

    # Filter by relevance
    good_results = [r for r in results if r[1] >= min_relevance]

    if good_results:
        context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in good_results])
        confidence_note = ""
    else:
        # Still use weak matches if nothing meets threshold
        context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in results])
        confidence_note = "(⚠️ This answer is based on low-confidence matches, may be incomplete.)\n\n"

    # Prompt formatting
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    # Call LLM
    model = ChatOpenAI()
    response_text = model.predict(prompt)

    # Gather all sources
    sources = [doc.metadata.get("source", "Unknown") for doc, _ in results]

    return {
        "response": confidence_note + response_text,
        "sources": sources,
        "chunks": [doc.page_content for doc, _ in results]  # include raw chunks for display
    }

def search_query(query_text: str):
    """Wrapper for Flask"""
    return search_db(query_text, k=5)
