import os
from typing import Dict, Any, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain.agents import create_agent

from rag_engine import retrieve_context
from database import create_ticket, get_session_messages

SYSTEM_PROMPT = """You are a helpful RAG Knowledge & Workflow Assistant Agent.
You have access to two tools:
1. `search_knowledge_base`: Use this whenever the user asks questions about uploaded documents, policies, specs, or company knowledge. Always ground your answer in retrieved context and cite the source name.
2. `draft_support_ticket`: Use this whenever the user asks to create, log, draft, or raise a support ticket, bug report, or action item.

Guidelines:
- Keep answers concise, accurate, and grounded.
- Never fabricate document facts if the knowledge base does not contain them.
- When you draft a ticket, clearly confirm the Ticket ID, Title, Priority, and Category in your reply.
"""


def build_agent(session_id: str, drafted_tickets_tracker: List[Dict], sources_tracker: List[str]):
    @tool
    def search_knowledge_base(query: str) -> str:
        """Search the uploaded document knowledge base using semantic vector similarity."""
        context, sources = retrieve_context(query, k=4)
        for s in sources:
            if s not in sources_tracker:
                sources_tracker.append(s)
        return context

    @tool
    def draft_support_ticket(
        title: str,
        description: str,
        priority: str = "Medium",
        category: str = "General",
    ) -> str:
        """Draft a structured support/workflow ticket via the backend ticket API.
        priority must be one of: Low, Medium, High, Critical.
        """
        valid_priorities = {"Low", "Medium", "High", "Critical"}
        normalized_priority = priority.capitalize() if priority.capitalize() in valid_priorities else "Medium"
        ticket = create_ticket(
            title=title,
            description=description,
            priority=normalized_priority,
            category=category,
            session_id=session_id,
        )
        drafted_tickets_tracker.append(ticket)
        return (
            f"Ticket drafted successfully.\n"
            f"ID: {ticket['id']}\n"
            f"Title: {ticket['title']}\n"
            f"Priority: {ticket['priority']}\n"
            f"Category: {ticket['category']}\n"
            f"Status: {ticket['status']}"
        )

    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider == "openai":
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        llm = ChatOpenAI(model=model_name, temperature=0)
    else:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        llm = ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=api_key)

    tools = [search_knowledge_base, draft_support_ticket]
    return create_agent(model=llm, tools=tools, system_prompt=SYSTEM_PROMPT)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(p for p in parts if p)
    return str(content or "")


async def run_agent_chat(session_id: str, user_message: str) -> Dict[str, Any]:
    history_rows = get_session_messages(session_id)
    messages = []
    # Keep last 12 messages for clean context window
    for row in history_rows[-12:]:
        if row["role"] == "user":
            messages.append(HumanMessage(content=row["content"]))
        elif row["role"] == "assistant":
            messages.append(AIMessage(content=row["content"]))
    messages.append(HumanMessage(content=user_message))

    drafted_tickets: List[Dict] = []
    sources: List[str] = []

    agent = build_agent(session_id, drafted_tickets, sources)
    result = await agent.ainvoke(
        {"messages": messages},
        config={"recursion_limit": 10},
    )

    output_messages = result.get("messages", [])
    answer = _extract_text(output_messages[-1].content) if output_messages else ""

    return {
        "answer": answer,
        "sources": sources,
        "drafted_tickets": drafted_tickets,
    }
