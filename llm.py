import re
import sys
from pathlib import Path
import httpx
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from config import (
    DEFAULT_SYSTEM_PROMPT,
    LLM_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    _normalize_base_url,
)
from graph import (
    ALL_GRAPH_TOOLS,
    find_louvain_community_members,
    find_path_between_entities,
    find_similar_nodes,
    find_top_central_nodes,
    retrieve_from_graph,
    trace_compound_pathway,
    trace_disease_pathway,
    trace_gene_pathway,
)


def strip_thinking(text: str) -> str:
    """Bersihkan blok <think>...</think> (khususnya pada model penalaran seperti Qwen3)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Jika tag <think> terpotong tanpa penutup
    if "<think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].replace("<think>", "")
    return cleaned.strip()


def extract_text(message: BaseMessage) -> str:
    """Ambil teks bersih dari AIMessage (otomatis membersihkan tag <think> Qwen3)."""
    if isinstance(message.content, str):
        return strip_thinking(message.content)
    text_attr = getattr(message, "text", None)
    if isinstance(text_attr, str) and text_attr:
        return strip_thinking(text_attr)
    return strip_thinking(str(message.content))


def detect_vllm_model(base_url: str, api_key: str) -> str:
    """Ambil ID model yang sedang aktif langsung dari endpoint /v1/models di vLLM Kaggle."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "ngrok-skip-browser-warning": "true",
    }
    try:
        resp = httpx.get(f"{base_url}/models", headers=headers, timeout=10.0)
        resp.raise_for_status()
        models = resp.json().get("data", [])
        if models and models[0].get("id"):
            return str(models[0]["id"])
    except Exception as err:
        raise RuntimeError(
            f"Gagal menghubungi server vLLM di '{base_url}/models': {err}\n"
            "Pastikan tunnel Kaggle (ngrok / cloudflare) sedang berjalan dan URL sudah benar."
        ) from err

    raise RuntimeError(
        f"Endpoint '{base_url}/models' tidak mengembalikan daftar model. "
        "Isi nama model secara manual pada LLM_MODEL."
    )


def get_llm(
    model: str | None = None,
    temperature: float = 0.0,
    base_url: str | None = None,
    api_key: str | None = None,
) -> ChatOpenAI:
    """Inisialisasi ChatOpenAI untuk server vLLM Kaggle."""
    effective_url = _normalize_base_url(base_url) if base_url else OPENAI_BASE_URL
    effective_key = (api_key or OPENAI_API_KEY or "EMPTY").strip() or "EMPTY"

    if not effective_url or "isi-url-tunnel-kaggle-kamu" in effective_url:
        raise RuntimeError(
            "Silakan isi OPENAI_BASE_URL di file .env (atau di Sidebar Streamlit) dengan URL tunnel vLLM Kaggle\n"
            "(contoh: https://xxxx.ngrok-free.app/v1)."
        )

    requested_model = (model or LLM_MODEL).strip()
    if not requested_model or requested_model.lower() == "auto":
        resolved_model = detect_vllm_model(effective_url, effective_key)
    else:
        resolved_model = requested_model

    return ChatOpenAI(
        model=resolved_model,
        temperature=temperature,
        api_key=effective_key,
        base_url=effective_url,
        default_headers={"ngrok-skip-browser-warning": "true"},
    )


def ask_llm(prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Panggilan sinkron sederhana ke vLLM tanpa tools/agent."""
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
    """GraphRAG langsung: ambil konteks dari Neo4j lalu kirim ke vLLM."""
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
    model: str | None = None,
    temperature: float = 0.0,
    base_url: str | None = None,
    api_key: str | None = None,
):
    """Bangun instance ChatOpenAI (vLLM) dan LangChain Agent."""
    llm = get_llm(
        model=model,
        temperature=temperature,
        base_url=base_url,
        api_key=api_key,
    )
    mcp_tools = await load_mcp_tools(server_script=server_script)
    tools = [*ALL_GRAPH_TOOLS, *mcp_tools]
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )
    return llm, agent


async def _fallback_graph_rag_turn(
    llm: ChatOpenAI,
    user_input: str,
    history: list,
    system_prompt: str,
) -> tuple[list, str, list[dict]]:
    """Fallback GraphRAG (1-hop maupun 2-3 hop) jika vLLM dijalankan tanpa --enable-auto-tool-choice."""
    extract_messages = [
        SystemMessage(
            content=(
                "You are an entity extractor for a biomedical graph query router.\n"
                "CRITICAL RULE: Extract ONLY the entity name that ALREADY APPEARS explicitly in the user's question. "
                "NEVER guess or invent an answer entity!\n"
                "- Example 1: 'penyakit apa yang diobati oleh aspirin?' -> mentions drug 'aspirin', so output: COMPOUND|Acetylsalicylic acid\n"
                "- Example 2: 'obat apa yang mengobati asma?' -> mentions disease 'asma', so output: DISEASE|asthma\n"
                "- Example 3: 'obat apa yang menyebabkan demam?' -> mentions side effect 'demam', so output: ENTITY|Fever\n\n"
                "Translate all extracted entity names into standard English / DrugBank generic names / HGNC gene symbols "
                "(e.g. Aspirin -> Acetylsalicylic acid, Paracetamol -> Acetaminophen, demam -> Fever), and output ONE line:\n"
                "- COMPOUND|<drug_en> (when the user names a drug/compound and asks what diseases it treats, its genes, or side effects)\n"
                "- GENE|<gene_symbol> (when the user names a gene, e.g. GENE|PTGS2)\n"
                "- DISEASE|<disease_en> (when the user names a specific disease, e.g. DISEASE|diabetes mellitus)\n"
                "- PATH|<entity_a_en>|<entity_b_en> (when the user names TWO entities and asks their connection)\n"
                "- CENTRALITY|<Gene/Compound/Disease/SideEffect>|<degree or betweenness> (when asking top central/hub/bridge entities)\n"
                "- SIMILAR|<entity_en> (when asking for entities similar to a named entity, e.g. SIMILAR|Ibuprofen)\n"
                "- COMMUNITY|<entity_en> (when asking for the Louvain cluster/community of a named entity)\n"
                "- ENTITY|<entity_en> (for general 1-hop lookup of a named side effect or entity, e.g. ENTITY|Fever)\n"
                "- NONE (if no biomedical query is present)\n"
                "Reply ONLY with that single line, nothing else."
            )
        ),
        HumanMessage(content=user_input),
    ]
    plan_resp = await llm.ainvoke(extract_messages)
    plan_line = extract_text(plan_resp).strip().splitlines()[0].strip().strip("\"'`.")

    graph_context = ""
    tool_traces: list[dict] = []
    parts = [p.strip() for p in plan_line.split("|")]
    kind = parts[0].upper() if parts else "NONE"

    if kind == "COMPOUND" and len(parts) >= 2 and parts[1]:
        graph_context = trace_compound_pathway(compound=parts[1])
        tool_traces.append({"tool": "trace_compound_pathway (GraphRAG)", "args": {"compound": parts[1]}, "output": graph_context})
    elif kind == "CENTRALITY" and len(parts) >= 2 and parts[1]:
        metric_arg = parts[2] if len(parts) >= 3 and parts[2] else "degree"
        graph_context = find_top_central_nodes(label=parts[1], metric=metric_arg, limit=10)
        tool_traces.append({"tool": "find_top_central_nodes (GraphRAG)", "args": {"label": parts[1], "metric": metric_arg}, "output": graph_context})
    elif kind == "SIMILAR" and len(parts) >= 2 and parts[1]:
        graph_context = find_similar_nodes(entity=parts[1], limit=10)
        tool_traces.append({"tool": "find_similar_nodes (GraphRAG)", "args": {"entity": parts[1]}, "output": graph_context})
    elif kind == "COMMUNITY" and len(parts) >= 2 and parts[1]:
        graph_context = find_louvain_community_members(entity=parts[1], limit=15)
        tool_traces.append({"tool": "find_louvain_community_members (GraphRAG)", "args": {"entity": parts[1]}, "output": graph_context})
    elif kind == "GENE" and len(parts) >= 2 and parts[1]:
        graph_context = trace_gene_pathway(gene=parts[1], limit=10)
        tool_traces.append({"tool": "trace_gene_pathway (GraphRAG)", "args": {"gene": parts[1]}, "output": graph_context})
    elif kind == "DISEASE" and len(parts) >= 2 and parts[1]:
        graph_context = trace_disease_pathway(disease=parts[1], limit=15)
        tool_traces.append({"tool": "trace_disease_pathway (GraphRAG)", "args": {"disease": parts[1], "limit": 15}, "output": graph_context})
    elif kind == "PATH" and len(parts) >= 3 and parts[1] and parts[2]:
        graph_context = find_path_between_entities(entity_a=parts[1], entity_b=parts[2], max_hops=3)
        tool_traces.append({"tool": "find_path_between_entities (GraphRAG)", "args": {"entity_a": parts[1], "entity_b": parts[2]}, "output": graph_context})
    elif kind == "ENTITY" and len(parts) >= 2 and parts[1]:
        graph_context = retrieve_from_graph(entity=parts[1], limit=25)
        tool_traces.append({"tool": "retrieve_from_graph (GraphRAG)", "args": {"entity": parts[1]}, "output": graph_context})
    elif kind != "NONE" and len(plan_line) <= 80:
        graph_context = retrieve_from_graph(entity=plan_line, limit=25)
        tool_traces.append({"tool": "retrieve_from_graph (GraphRAG)", "args": {"entity": plan_line}, "output": graph_context})

    augmented_user = (
        f"Konteks Knowledge Graph Neo4j Hetionet:\n{graph_context}\n\n"
        f"Pertanyaan User: {user_input}\n\n"
        "INSTRUKSI PENTING: Jawab HANYA berdasarkan fakta yang tertulis pada Konteks Knowledge Graph Neo4j Hetionet di atas. "
        "DILARANG mengarang klaim di luar konteks graf. Jika konteks graf menyatakan data tidak ditemukan, sampaikan dengan jujur bahwa data tidak ditemukan di graf Hetionet."
        if graph_context
        else user_input
    )

    response = await llm.ainvoke(
        [SystemMessage(content=system_prompt), *history, HumanMessage(content=augmented_user)]
    )
    answer = extract_text(response)
    new_history = [*history, HumanMessage(content=user_input), response]
    return new_history, answer, tool_traces


def _extract_new_tool_traces(new_messages: list[BaseMessage]) -> list[dict]:
    """Ambil daftar pemanggilan tool & outputnya pada giliran percakapan terbaru."""
    call_args_by_id: dict[str, dict] = {}
    traces: list[dict] = []

    for msg in new_messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tc_id = tc.get("id", "")
                call_args_by_id[tc_id] = {
                    "name": tc.get("name", "tool"),
                    "args": tc.get("args", {}),
                }
        elif isinstance(msg, ToolMessage):
            tc_id = getattr(msg, "tool_call_id", "")
            meta = call_args_by_id.get(tc_id, {})
            traces.append(
                {
                    "tool": meta.get("name") or getattr(msg, "name", None) or "graph_tool",
                    "args": meta.get("args", {}),
                    "output": extract_text(msg),
                }
            )
    return traces


async def run_chat_turn(
    llm: ChatOpenAI,
    agent,
    user_input: str,
    history: list,
    tools_supported: bool = True,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> tuple[list, str, list[dict], bool]:
    """
    Proses 1 giliran pesan dalam sesi chat (dipakai bersama oleh CLI main.py dan UI Streamlit app.py).
    Mengembalikan: (new_history, answer, tool_traces, tools_supported)
    """
    prev_len = len(history)
    turn_messages = [*history, HumanMessage(content=user_input)]

    if tools_supported:
        try:
            result = await agent.ainvoke({"messages": turn_messages})
            new_history = list(result["messages"])
            added_msgs = new_history[prev_len:]
            traces = _extract_new_tool_traces(added_msgs)
            answer = extract_text(new_history[-1])
            return new_history, answer, traces, True
        except Exception as tool_err:
            err_text = str(tool_err).lower()
            if any(
                kw in err_text
                for kw in (
                    "enable-auto-tool-choice",
                    "tool-call-parser",
                    "tool choice",
                    "tool_choice",
                    "support tool",
                )
            ):
                new_history, answer, traces = await _fallback_graph_rag_turn(
                    llm=llm,
                    user_input=user_input,
                    history=history,
                    system_prompt=system_prompt,
                )
                return new_history, answer, traces, False
            raise

    new_history, answer, traces = await _fallback_graph_rag_turn(
        llm=llm,
        user_input=user_input,
        history=history,
        system_prompt=system_prompt,
    )
    return new_history, answer, traces, False


async def run_agent(
    query: str,
    server_script: str = "server.py",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Jalankan satu pertanyaan lewat LangChain Agent."""
    llm, agent = await build_agent(
        server_script=server_script,
        system_prompt=system_prompt,
    )
    _, answer, _, _ = await run_chat_turn(
        llm=llm,
        agent=agent,
        user_input=query,
        history=[],
        tools_supported=True,
        system_prompt=system_prompt,
    )
    return answer


if __name__ == "__main__":
    from main import main

    main()
