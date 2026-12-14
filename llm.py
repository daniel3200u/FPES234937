import asyncio
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

DEFAULT_SYSTEM_PROMPT = (
    "You're a Biomedic Expert who help to analyst"
    "knowledge graph Hetionet (Gene, Compound, Disease, SideEffect)."
)


def get_llm(model: str | None = None, temperature: float = 0.0) -> ChatOpenAI:
    """Inisialisasi model ChatOpenAI melalui LangChain."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY belum diset. Buat file .env dengan isi:\n"
            "OPENAI_API_KEY=sk-...\n"
            "(Opsional: OPENAI_BASE_URL=... dan LLM_MODEL=gpt-4o-mini)"
        )

    resolved_model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
    base_url = os.getenv("OPENAI_BASE_URL") or None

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
    response = llm.invoke(messages)
    return str(response.content)


async def load_mcp_tools(server_script: str = "server.py") -> list:
    """Muat tools dari MCP server lokal jika file server dan adapter tersedia."""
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


async def run_agent(
    query: str,
    server_script: str = "server.py",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Jalankan LangChain Agent (otomatis memakai MCP tools jika server.py tersedia)."""
    llm = get_llm()
    tools = await load_mcp_tools(server_script=server_script)

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )
    result = await agent.ainvoke({"messages": [("user", query)]})
    return str(result["messages"][-1].content)


if __name__ == "__main__":
    user_query = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "Jelaskan secara singkat hubungan Compound dan Disease pada Hetionet."
    )

    try:
        answer = asyncio.run(run_agent(user_query))
        print(answer)
    except RuntimeError as err:
        print(f"[Konfigurasi diperlukan] {err}")
