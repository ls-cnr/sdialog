import requests
from typing import Optional, List, Callable

from sdialog.agents import Agent
from sdialog.personas import BasePersona


def create_rag_tool(
    retriever_url: str,
    index_name: str,
    docs_k: int
) -> Callable:
    """Create a RAG search tool with the specified configuration.

    Args:
        retriever_url: URL of the retrieval server.
        index_name: Name of the index to search.
        docs_k: Number of documents to retrieve.

    Returns:
        A 'tool' function specific for knowledge base search.
    """

    def search_the_retriever(query: str) -> str:
        """Use the retriever for searching relevant information.

            Args:
                query: The search query to find relevant documents.

            Returns:
                Retrieved documents as context.
            """
        try:
            response = requests.get(
                f"{retriever_url}/search",
                params={
                    "index_name": index_name,
                    "query": query,
                    "top_k": docs_k
                },
                timeout=10
            )
            response.raise_for_status()
            docs = response.json().get("documents", [])

            if not docs:
                return "No relevant documents found."

            # Format documents for the LLM
            formatted = []
            for i, doc in enumerate(docs, 1):
                formatted.append(f"[Document {i}]:\n{doc}")

            return "\n\n".join(formatted)

        except requests.exceptions.Timeout:
            return "Error: Knowledge base search timed out."
        except requests.exceptions.ConnectionError:
            return "Error: Could not connect to knowledge base server."
        except Exception as e:
            return f"Error searching knowledge base: {str(e)}"

    return search_the_retriever


class Counsellor(BasePersona):
    """Counsellor universitario che aiuta gli studenti ad orientarsi nella scelta."""
    name: str = "Counsellor"

    def prompt(self) -> str:
        return """You are a university counsellor.
Help the students select their courses.
Answer always in english."""


agent = Agent(
    persona=Counsellor(),
    model="openai:llama3.1:8b",
    openai_api_base="http://localhost:11434/v1",
    openai_api_key="EMPTY",
    tools = [create_rag_tool("http://localhost:7997","rag_chunks",3)]
)

# Modalità interattiva
print("\n Interactive Mode (write 'quit' for exit)\n")
while True:
    question = input("Student: ").strip()
    if question.lower() in ['quit', 'exit', 'q']:
        break
    if not question:
        continue

    try:
        reply = agent(question)
        print(f"\nCounsellor: {reply}\n")
    except Exception as e:
        print(f"Errore: {e}\n")
