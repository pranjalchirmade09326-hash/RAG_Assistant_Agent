import os
from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.agents import create_tool_calling_agent, AgentExecutor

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


def build_agent_executor(session_id: str, drafted_tickets_tracker: List[Dict], sources_tracker: List[str]) -> AgentExecutor:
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

    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    llm = ChatOpenAI(model=model_name, temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    tools = [search_knowledge_base, draft_support_ticket]
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=False, max_iterations=4)


async def run_agent_chat(session_id: str, user_message: str) -> Dict[str, Any]:
    history_rows = get_session_messages(session_id)
    chat_history = []
    # Keep last 12 messages for clean context window
    for row in history_rows[-12:]:
        if row["role"] == "user":
            chat_history.append(HumanMessage(content=row["content"]))
        elif row["role"] == "assistant":
            chat_history.append(AIMessage(content=row["content"]))

    drafted_tickets: List[Dict] = []
    sources: List[str] = []

    executor = build_agent_executor(session_id, drafted_tickets, sources)
    result = await executor.ainvoke({
        "input": user_message,
        "chat_history": chat_history,
    })

    return {
        "answer": result.get("output", ""),
        "sources": sources,
        "drafted_tickets": drafted_tickets,
    }
