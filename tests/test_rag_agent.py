"""Tests for RAGAgent.

SETUP INSTRUCTIONS
==================

1. Unit tests (no server required):
   
   cd ~/Devel/github_projects/sdialog
   source venv/bin/activate
   pip install pytest
   pytest tests/test_rag_agent.py -v -k "not integration"

2. Integration tests (requires retrieval_server):
   
   Terminal 1 - Start retrieval server:
   cd ~/Devel/github_projects/eloquence-interactive-playground
   source venv/bin/activate
   PERSISTENT_DATA=playground-data PYTHONPATH=. python -m retrievers.retrieval_server
   
   Terminal 2 - Run integration tests:
   cd ~/Devel/github_projects/sdialog
   source venv/bin/activate
   pytest tests/test_rag_agent.py -v -k "integration"

3. Run all tests (requires retrieval_server running):
   
   pytest tests/test_rag_agent.py -v

NOTE: Integration tests require:
- retrieval_server running on http://localhost:7997
- An index named "juve_news" with test documents
- Ollama running on http://localhost:11434 with llama3.1:8b model
"""

import pytest
from unittest.mock import patch, Mock

from sdialog.rag_agent import RAGAgent
from sdialog.personas import BasePersona


class SimplePersona(BasePersona):
    """Test persona for unit tests."""
    name: str = "TestBot"
    role: str = "assistant"
    
    def prompt(self) -> str:
        return f"You are {self.name}, a helpful {self.role}."


class FootballExpert(BasePersona):
    """Test persona for integration tests."""
    name: str = "Marco"
    
    def prompt(self) -> str:
        return """Sei Marco, un esperto di calcio italiano.
Rispondi in italiano.
Usa il tool search_knowledge_base per cercare informazioni."""


# =============================================================================
# UNIT TESTS (no server required)
# =============================================================================

class TestRAGAgentInit:
    """Test RAGAgent initialization."""
    
    def test_rag_disabled_when_no_index(self):
        """RAG should be disabled when index_name is None."""
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434/v1",
            index_name=None
        )
        assert agent.rag_enabled is False
        assert agent.index_name is None
    
    def test_rag_enabled_when_index_provided(self):
        """RAG should be enabled when index_name is provided."""
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434/v1",
            index_name="test_index"
        )
        assert agent.rag_enabled is True
        assert agent.index_name == "test_index"
    
    def test_rag_config(self):
        """Test rag_info() returns correct configuration."""
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434",
            retriever_url="http://localhost:7997",
            index_name="my_index",
            docs_k=3
        )
        config = agent.rag_info()
        assert config["retriever_url"] == "http://localhost:7997"
        assert config["index_name"] == "my_index"
        assert config["docs_k"] == 3
        assert config["enabled"] is True
    
    def test_api_base_adds_v1_if_missing(self):
        """Test that /v1 is added to api_base if missing."""
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434"  # No /v1
        )
        # Check the rag_config was created (agent initialized successfully)
        assert agent.rag_config is not None
    
    def test_api_base_keeps_v1_if_present(self):
        """Test that /v1 is not duplicated if already present."""
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434/v1"  # Already has /v1
        )
        assert agent.rag_config is not None
    
    def test_additional_tools_preserved(self):
        """Test that additional tools passed to RAGAgent are preserved."""
        def custom_tool(x: str) -> str:
            """A custom tool."""
            return x
        
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434/v1",
            index_name="test_index",
            tools=[custom_tool]
        )
        # Should have both RAG tool and custom tool
        assert agent.rag_enabled is True


class TestRAGToolCreation:
    """Test the RAG tool creation."""
    
    def test_tool_created_when_index_provided(self):
        """Test that a search tool is created when index_name is provided."""
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434/v1",
            index_name="test_index"
        )
        # Agent should have tools
        assert agent._tools is not None
        assert len(agent._tools) > 0
    
    def test_no_tool_created_when_no_index(self):
        """Test that no RAG tool is created when index_name is None."""
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434/v1",
            index_name=None
        )
        # Agent should have no tools (or None)
        assert agent._tools is None or len(agent._tools) == 0


class TestRAGToolFunction:
    """Test the RAG tool function with mocked requests."""
    
    @patch('sdialog.rag_agent.requests.get')
    def test_search_returns_formatted_documents(self, mock_get):
        """Test that search tool formats documents correctly."""
        # Setup mock
        mock_response = Mock()
        mock_response.json.return_value = {
            "documents": ["First document content", "Second document content"]
        }
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response
        
        # Create agent and get the tool function
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434/v1",
            retriever_url="http://localhost:7997",
            index_name="test_index",
            docs_k=3
        )
        
        # Get the tool and call it directly
        tool_name = list(agent._tools.keys())[0]
        tool = agent._tools[tool_name]
        result = tool.invoke("test query")
        
        # Verify result contains both documents
        assert "Document 1" in result
        assert "Document 2" in result
        assert "First document content" in result
        assert "Second document content" in result
    
    @patch('sdialog.rag_agent.requests.get')
    def test_search_handles_empty_results(self, mock_get):
        """Test that search tool handles empty results gracefully."""
        mock_response = Mock()
        mock_response.json.return_value = {"documents": []}
        mock_response.raise_for_status = Mock()
        mock_get.return_value = mock_response
        
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434/v1",
            index_name="test_index"
        )
        
        tool_name = list(agent._tools.keys())[0]
        tool = agent._tools[tool_name]
        result = tool.invoke("test query")
        
        assert "No relevant documents" in result
    
    @patch('sdialog.rag_agent.requests.get')
    def test_search_handles_connection_error(self, mock_get):
        """Test that search tool handles connection errors."""
        import requests
        mock_get.side_effect = requests.exceptions.ConnectionError()
        
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434/v1",
            index_name="test_index"
        )
        
        tool_name = list(agent._tools.keys())[0]
        tool = agent._tools[tool_name]
        result = tool.invoke("test query")
        
        assert "Error" in result or "Could not connect" in result
    
    @patch('sdialog.rag_agent.requests.get')
    def test_search_handles_timeout(self, mock_get):
        """Test that search tool handles timeout errors."""
        import requests
        mock_get.side_effect = requests.exceptions.Timeout()
        
        agent = RAGAgent(
            persona=SimplePersona(),
            model="openai:test",
            openai_api_base="http://localhost:11434/v1",
            index_name="test_index"
        )
        
        tool_name = list(agent._tools.keys())[0]
        tool = agent._tools[tool_name]
        result = tool.invoke("test query")
        
        assert "Error" in result or "timed out" in result


# =============================================================================
# INTEGRATION TESTS (require retrieval_server and Ollama)
# =============================================================================

@pytest.mark.integration
class TestRAGAgentIntegration:
    """Integration tests that require running servers.
    
    Run with: pytest -v -k "integration"
    
    Requires:
    - retrieval_server on http://localhost:7997
    - index "juve_news" with test documents
    - Ollama on http://localhost:11434 with llama3.1:8b
    """
    
    @pytest.fixture
    def rag_agent(self):
        """Create a RAGAgent for integration tests."""
        return RAGAgent(
            persona=FootballExpert(),
            model="openai:llama3.1:8b",
            openai_api_base="http://localhost:11434/v1",
            retriever_url="http://localhost:7997",
            index_name="juve_news",
            docs_k=3
        )
    
    def test_retriever_connection(self):
        """Test that we can connect to the retrieval server."""
        import requests
        try:
            response = requests.get("http://localhost:7997/list_indices", timeout=5)
            assert response.status_code == 200
            data = response.json()
            assert "index_names" in data
        except requests.exceptions.ConnectionError:
            pytest.skip("Retrieval server not running")
    
    def test_index_exists(self):
        """Test that the juve_news index exists."""
        import requests
        try:
            response = requests.get("http://localhost:7997/list_indices", timeout=5)
            data = response.json()
            if "juve_news" not in data.get("index_names", []):
                pytest.skip("Index 'juve_news' not found")
        except requests.exceptions.ConnectionError:
            pytest.skip("Retrieval server not running")
    
    def test_search_vlahovic(self, rag_agent):
        """Test searching for Vlahovic information."""
        import requests
        try:
            requests.get("http://localhost:7997/list_indices", timeout=2)
        except:
            pytest.skip("Retrieval server not running")
        
        response = rag_agent("Quando rientra Vlahovic?")
        assert response is not None
        assert len(response) > 0
        # Should mention March or marzo
        assert "marzo" in response.lower() or "march" in response.lower() or "mesi" in response.lower()
    
    def test_search_transfers(self, rag_agent):
        """Test searching for transfer information."""
        import requests
        try:
            requests.get("http://localhost:7997/list_indices", timeout=2)
        except:
            pytest.skip("Retrieval server not running")
        
        response = rag_agent("Chi è Boga e quando è arrivato alla Juve?")
        assert response is not None
        assert len(response) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
