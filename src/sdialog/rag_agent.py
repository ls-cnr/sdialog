"""
RAGAgent for sdialog.
This module provides a RAGAgent class that extends the base Agent
with Retrieval-Augmented Generation capabilities using the tool-based approach.
"""

import requests
from typing import Optional, List, Callable

from langchain_core.tools import tool

from sdialog.agents import Agent
from sdialog.personas import BasePersona



class RAGAgent(Agent):
    """Agent with built-in RAG tool for knowledge base retrieval.

    Attributes:
        rag_config: Dictionary containing RAG configuration parameters.
    """

    def __init__(
        self,
        persona: BasePersona,
        model: str,
        openai_api_base: str,
        retriever_url: str = "http://localhost:7997",
        index_name: Optional[str] = None,
        docs_k: int = 5,
        openai_api_key: str = "EMPTY",
        tools: Optional[List[Callable]] = None,
        **kwargs
    ):
        """Initialize the RAGAgent as a normal Agent with additional args:

            retriever_url: URL of the retrieval server.
            index_name: Name of the vector store index to search.
                       If None, RAG tool is not added.
            docs_k: Number of documents to retrieve.
        """
        # Store RAG configuration
        self.rag_config = {
            "retriever_url": retriever_url,
            "index_name": index_name,
            "docs_k": docs_k,
            "enabled": index_name is not None
        }

        # Prepare tools list
        all_tools = list(tools) if tools else []

        # Create and add RAG tool if index_name is provided
        if index_name is not None:
            rag_tool = self._create_rag_tool(retriever_url, index_name, docs_k)
            all_tools.append(rag_tool)

        # Initialize parent Agent
        super().__init__(
            persona=persona,
            model=model,
            openai_api_base=openai_api_base,
            openai_api_key=openai_api_key,
            tools=all_tools if all_tools else None,
            **kwargs
        )

    def _create_rag_tool(
        self,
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

        def search_knowledge_base(query: str) -> str:
            """Search the knowledge base for relevant information.

                Use this tool to find specific information stored in the document database.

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

        return search_knowledge_base

    @property
    def rag_enabled(self) -> bool:
        """Check if RAG is enabled for this agent."""
        return self.rag_config["enabled"]

    @property
    def index_name(self) -> Optional[str]:
        """Get the configured index name."""
        return self.rag_config["index_name"]

    def rag_info(self) -> dict:
        """Return the RAG configuration.

        Returns:
            Dictionary with retriever_url, index_name, docs_k, and enabled status.
        """
        return self.rag_config.copy()
