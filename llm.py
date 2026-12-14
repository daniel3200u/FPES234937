import sys
from pathlib import Path
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from config import (
    DEFAULT_SYSTEM_PROMPT,
    GOOGLE_API_KEY,
    GOOGLE_GENAI_USE_VERTEXAI,
    LLM_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENROUTER_API_KEY,
)
from graph import retrieve_from_graph, search_hetionet_graph


def extract_text(message: BaseMessage) -> str:
    """Ambil teks bersih dari AIMessage (mendukung Gemini content blocks maupun string biasa)."""
    text_attr = getattr(message, "text", None)
    if isinstance(text_attr, str) and text_attr:
        return text_attr
    if isinstance(message.content, str):
        return message.content
    if isinstance(message.content, list):
        parts = [
            block.get("text", "")
            for block in message.content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        joined = "\n".join(p for p in parts if p)
        if joined:
            return joined
    return str(message.content)


def get_llm(model: str | None = None, temperature: float = 0.0) -> BaseChatModel:
    """Inisialisasi model LLM via LangChain (Gemini / OpenRouter / OpenAI)."""
    if GOOGLE_API_KEY:
        resolved_model = model or LLM_MODEL
        if GOOGLE_GENAI_USE_VERTEXAI is not None:
            use_vertex = GOOGLE_GENAI_USE_VERTEXAI.lower() in {"true", "1"}
        else:
            use_vertex = GOOGLE_API_KEY.startswith("AQ.")

        return ChatGoogleGenerativeAI(
            model=resolved_model,
            temperature=temperature,
            api_key=GOOGLE_API_KEY,
            vertexai=use_vertex,
        )

    api_key = OPENROUTER_API_KEY or OPENAI_API_KEY
    if not api_key:
        raise RuntimeError(
            "API key belum diset di .env:\n"
            "GOOGLE_API_KEY=... (atau OPENROUTER_API_KEY / OPENAI_API_KEY)"
        )

    base_url = (
        OPENAI_BASE_URL or "https://openrouter.ai/api/v1"
        if OPENROUTER_API_KEY
        else (OPENAI_BASE_URL or None)
    )
    resolved_model = model or LLM_MODEL
    return ChatOpenAI(
        model=resolved_model,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
    )


def ask_llm(prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Panggilan sinkron sederhana ke LLM tanpa tools/agent."""
    llm = get_llm()
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt),
    ]
    return extract_text(llm.invoke(messages))


def ask_with_graph(
    question: str,
    entity: str,
    rel_type: str | None = None,
    limit: int = 25,
) -> str:
    """GraphRAG sederhana: ambil konteks dari Neo4j lalu kirim ke LLM."""
    graph_context = retrieve_from_graph(entity=entity, rel_type=rel_type, limit=limit)
    augmented_prompt = (
        f"Konteks dari Knowledge Graph Hetionet:\n{graph_context}\n\n"
        f"Pertanyaan:\n{question}\n\n"
        "Jawab berdasarkan konteks graph di atas. Sebutkan jika informasi tidak ada di graph."
    )
    return ask_llm(augmented_prompt)


async def load_mcp_tools(server_script: str = "server.py") -> list:
    """Muat tools tambahan dari MCP server jika server.py tersedia."""
    script_path = Path(server_script)
    if not script_path.exists():
        return []

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as exc:
        raise RuntimeError(
            "Paket 'langchain-mcp-adapters' belum terpasang. "
            "Jalankan: pip install langchain-mcp-adapters mcp"
        ) from exc

    client = MultiServerMCPClient(
        {
            "graph_server": {
                "command": sys.executable,
                "args": [str(script_path.resolve())],
                "transport": "stdio",
            }
        }
    )
    return await client.get_tools()


async def build_agent(
    server_script: str = "server.py",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
):
    """Bangun instance LLM dan LangChain Agent."""
    llm = get_llm()
    mcp_tools = await load_mcp_tools(server_script=server_script)
    tools = [search_hetionet_graph, *mcp_tools]
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )
    return llm, agent


async def run_agent(
    query: str,
    server_script: str = "server.py",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Jalankan satu pertanyaan lewat LangChain Agent."""
    _, agent = await build_agent(
        server_script=server_script,
        system_prompt=system_prompt,
    )
    result = await agent.ainvoke({"messages": [("user", query)]})
    return extract_text(result["messages"][-1])


if __name__ == "__main__":
    from main import main

    main()
