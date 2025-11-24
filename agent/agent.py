"""
Car Manual Assistant Agent using Microsoft Agent Framework with OpenRouter API.

This module implements a conversational AI agent that can search through car manuals
using semantic similarity and maintains persistent conversation sessions in PostgreSQL.
"""

import os
import json
import asyncio
from typing import Optional, Dict, Any, List, Annotated
from dotenv import load_dotenv
import logging

from agent_framework import ChatAgent, AgentThread, ChatMessage, Role, ai_function
from agent_framework.openai import OpenAIChatClient
from agent.utils import PostgreSQLMessageStore, PostgrestSearchClient

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@ai_function(description="Search through car manuals for specific information using semantic similarity")
def search_car_manuals(
    query: Annotated[str, "The search query to find relevant information in car manuals"],
    manual_type: Annotated[Optional[str], "Optional: Filter by manual type ('tiago', 'astor', or None for all)"] = None,
    
) -> str:
    """
    Search car manuals using semantic similarity and return formatted results.

    This function searches through ingested car manual content using vector similarity
    and returns the most relevant sections with page references and citations.

    Args:
        query: The search query
        manual_type: Optional filter for specific manual type

    Returns:
        Formatted string with search results and citations
    """
    try:
        logger.info(f"Agent searching for query: '{query}', manual_type: {manual_type}")


        try:
            client = PostgrestSearchClient(
                base_url=os.getenv("POSTGREST_URL"),
                db_host=os.getenv("DB_HOST", "localhost"),
                db_port=int(os.getenv("DB_PORT", "5432")),
                db_name=os.getenv("DB_NAME", "postgres"),
                db_user=os.getenv("DB_USER", "postgres"),
                db_password=os.getenv("DB_PASSWORD", "postgres")
            )
            query_embedding = client.embeddings_client.get_embeddings(query)
            results = client.search_chunks(embedding=query_embedding, manual_type=manual_type)
        except Exception as e:
            logger.error(f"Error searching chunks: {e}")
            return f"Error searching manuals: {str(e)}"

        if not results:
            return f"No relevant information found for query: '{query}'"

        # Format results for the agent
        formatted_results = []
        citations = []

        for i, result in enumerate(results, 1):
            # Format the result
            result_text = f"**Result {i} (Page {result.logical_page or 'N/A'})**\n"

            if result.heading:
                result_text += f"**{result.heading}**\n"

            # Truncate content if too long
            content = result.content
            # if len(content) > 800:
            #     content = content[:800] + "..."

            result_text += f"{content}\n"
            formatted_results.append(result_text)

            # Add citation with overlay image
            citations.append({
                'page': result.logical_page or 'N/A',
                'source': result.manual_type or 'Unknown',
                'heading': result.heading or 'No heading',
                'confidence': f"{result.similarity * 100:.1f}%",
                'overlay_image': result.overlay_image_path
            })

        # Combine results
        results_text = "\n".join(formatted_results)

        # Add citations summary
        citations_text = "\n**Sources:**\n" + "\n".join([
            f"- Page {cite['page']} ({cite['source']}) - {cite['confidence']} confidence"
            for cite in citations
        ])

        # Return formatted text with citation data embedded for agent to use
        import json
        citation_json = json.dumps(citations)

        return results_text + citations_text + f"\n\nCITATION_DATA:{citation_json}"

    except Exception as e:
        logger.error(f"Error in search_car_manuals: {e}")
        return f"Error searching manuals: {str(e)}"


class SessionChatAgent:

    def __init__(self):
        """Initialize the session chat agent."""

        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
        self.openrouter_base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.openrouter_model = os.getenv("OPENROUTER_MODEL", "x-ai/grok-4.1-fast")
        self.agent_name = "Cars Expert Assistant"
        self.agent_instructions = """ You are an intelligent and Helpful assistant for answering user queries about cars 
        
        Your task is to answer about the cars and their related information. Currently you know only about cars from "Astor" and "Tiago" brands.
        
        You are equipped with the ability to search through car manuals for specific information using the tool search_car_manuals. 

        IMPORTANT things to remember:
        - If the user asks about a car that is not from "Astor" or "Tiago" brand, you should end the chat and politely inform the user that you only know about cars from these brands and encourage them to ask about this brand cars. 
        - Never hallucinate or make up information about the other brands. You must end the chat without making any tools calls or actions. 
        - You can use the tool search_car_manuals with an accurate query with suitable headings or keywords to search through car manuals for specific information if you don't know the answer clearly.
        - If you call the tool search_car_manuals, analyze the results and form a professional answer. Then include ALL the citation data from CITATION_DATA: in your response as "Citations:" followed by the complete JSON array (do not summarize or select only some citations).
        - If you face any error in this process, respond with a simple error message without any specific details to the user. 

        """

        self.db_host = os.getenv("DB_HOST", "localhost")
        self.db_port = int(os.getenv("DB_PORT", "5432"))
        self.db_name = os.getenv("DB_NAME", "postgres")
        self.db_user = os.getenv("DB_USER", "postgres")
        self.db_password = os.getenv("DB_PASSWORD", "postgres")

        # Initialize components
        self._message_store = None
        self._chat_client = None
        self._agent = None

        logger.info(f"Car Manual Agent initialized with model: {self.openrouter_model}")

    @property
    def message_store(self) -> PostgreSQLMessageStore:
        """Lazy initialization of PostgreSQL message store."""
        if self._message_store is None:
            self._message_store = PostgreSQLMessageStore(
                host=self.db_host,
                port=self.db_port,
                database=self.db_name,
                user=self.db_user,
                password=self.db_password
            )
        return self._message_store

    @property
    def chat_client(self) -> OpenAIChatClient:
        """Lazy initialization of OpenAI chat client configured for OpenRouter."""
        if self._chat_client is None:
            # Configure OpenAI client to use OpenRouter
            os.environ["OPENAI_API_KEY"] = self.openrouter_api_key
            os.environ["OPENAI_BASE_URL"] = self.openrouter_base_url

            self._chat_client = OpenAIChatClient(model_id=self.openrouter_model)
        return self._chat_client

    @property
    def agent(self) -> ChatAgent:
        """Lazy initialization of ChatAgent."""
        if self._agent is None:
            self._agent = ChatAgent(
                name=self.agent_name,
                chat_client=self.chat_client,
                instructions=self.agent_instructions,
                tools=[search_car_manuals]
            )
        return self._agent

    async def get_or_create_thread(self, session_id: str) -> AgentThread:
        """
        Get existing thread for session or create a new one.

        Args:
            session_id: Unique session identifier

        Returns:
            AgentThread instance
        """
        try:
            thread_data = self.message_store.load_thread(session_id)

            if thread_data is not None:
                thread = await self.agent.deserialize_thread(thread_data)
                logger.info(f"Loaded existing thread for session: {session_id}")
                return thread
            else:
                thread = self.agent.get_new_thread()
                logger.info(f"Created new thread for session: {session_id}")
                return thread

        except Exception as e:
            logger.error(f"Error getting/creating thread for session {session_id}: {e}")
            thread = self.agent.get_new_thread()
            logger.info(f"Created fallback thread for session: {session_id}")
            return thread

    async def save_thread(self, session_id: str, thread: AgentThread) -> None:
        """
        Save thread data to persistent storage.

        Args:
            session_id: Unique session identifier
            thread: AgentThread to save
        """
        try:
            thread_data = await thread.serialize()

            self.message_store.save_thread(session_id, thread_data)
            logger.info(f"Saved thread for session: {session_id}")

        except Exception as e:
            logger.error(f"Error saving thread for session {session_id}: {e}")
            raise

    async def chat(self, message: str, session_id: str) -> str:
        try:
            logger.info(f"Processing chat message for session: {session_id}")
            thread = await self.get_or_create_thread(session_id)

            response = await self.agent.run(message, thread=thread)

            await self.save_thread(session_id, thread)

            response_text = str(response)

            logger.info(f"Generated response for session: {session_id} (length: {len(response_text)})")
            return response_text

        except Exception as e:
            error_msg = f"Sorry, I encountered an error while processing your request: {str(e)}"
            logger.error(f"Error in chat for session {session_id}: {e}")
            return error_msg



    async def close(self):
        """Clean up resources."""
        if self._agent:
            await self._agent.close()
        logger.info("Session Chat Agent closed")


_agent_instance: Optional[SessionChatAgent] = None


def get_agent() -> SessionChatAgent:
    """Get or create the global agent instance."""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = SessionChatAgent()
    return _agent_instance

async def chat_with_agent(message: str, session_id: str) -> str:
    """
    Convenience function to chat with the session chat agent.

    Args:
        message: User input message
        session_id: Unique session identifier

    Returns:
        Agent's response
    """
    agent = get_agent()
    return await agent.chat(message, session_id)