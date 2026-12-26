import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
import tiktoken
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from configs.config import (
    DEFAULT_SYSTEM_PROMPT,
    EVAL_CONFIG,
    GENERATOR_CONFIG,
    LLM_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    _normalize_base_url,
)
from src.graph import (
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

DEFAULT_ENCODING = EVAL_CONFIG.get("fallback_tokenizer", "cl100k_base")


# ================= UTILITAS TOKEN & LOGGING PANGGILAN =================

def count_text_tokens(text: str, encoding_name: str = DEFAULT_ENCODING) -> int:
    """Hitung token menggunakan tokenizer tiktoken sebagai cadangan bila API tidak mengirim usage."""
    if not text:
        return 0
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def count_messages_tokens(messages: list[Any], encoding_name: str = DEFAULT_ENCODING) -> int:
    """Estimasi token prompt penuh dari daftar pesan OpenAI dict atau LangChain BaseMessage."""
    parts: list[str] = []
    for msg in messages:
        if isinstance(msg, dict):
            role = str(msg.get("role", ""))
            content = msg.get("content") or ""
            parts.append(f"{role}: {content}")
        else:
            role = getattr(msg, "type", msg.__class__.__name__)
            content = getattr(msg, "content", "") or ""
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            parts.append(f"{role}: {content}")
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                parts.append(json.dumps(tool_calls, ensure_ascii=False))
    return count_text_tokens("\n".join(parts), encoding_name=encoding_name)


def extract_openai_usage(resp: Any) -> tuple[int | None, int | None, str]:
    """Ambil prompt_tokens dan completion_tokens dari objek respons OpenAI SDK."""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return None, None, "none"
    p_tok = getattr(usage, "prompt_tokens", None)
    c_tok = getattr(usage, "completion_tokens", None)
    if p_tok is not None and c_tok is not None:
        return int(p_tok), int(c_tok), "api"
    return None, None, "none"


def extract_langchain_usage(message: Any) -> tuple[int | None, int | None, str]:
    """Ambil input_tokens dan output_tokens dari AIMessage LangChain (usage_metadata / response_metadata)."""
    um = getattr(message, "usage_metadata", None)
    if isinstance(um, dict):
        in_tok = um.get("input_tokens")
        out_tok = um.get("output_tokens")
        if in_tok is not None and out_tok is not None:
            return int(in_tok), int(out_tok), "api"

    rm = getattr(message, "response_metadata", None)
    if isinstance(rm, dict):
        tu = rm.get("token_usage") or rm.get("usage")
        if isinstance(tu, dict):
            in_tok = tu.get("prompt_tokens", tu.get("input_tokens"))
            out_tok = tu.get("completion_tokens", tu.get("output_tokens"))
            if in_tok is not None and out_tok is not None:
                return int(in_tok), int(out_tok), "api"

    return None, None, "none"


def build_call_log_entry(
    *,
    qid: str | None,
    config_name: str,
    role: str,
    model: str,
    temperature: float,
    max_tokens: int | None,
    seed: int | None,
    prompt_tokens: int,
    completion_tokens: int,
    token_source: str,
    extra: dict | None = None,
) -> dict:
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "qid": qid,
        "config": config_name,
        "role": role,
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(prompt_tokens) + int(completion_tokens),
        "token_source": token_source,
    }
    if extra:
        entry.update(extra)
    return entry


def append_call_logs(log_path: str | Path, entries: list[dict]) -> None:
    if not entries:
        return
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ================= KLIEN LLM, AGENT, & FALLBACK GRAPHRAG =================

def strip_thinking(text: str) -> str:
    """Bersihkan blok <think>...</think> (khususnya pada model penalaran seperti Qwen3)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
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
    temperature: float | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
) -> ChatOpenAI:
    """Inisialisasi ChatOpenAI untuk server vLLM Kaggle dengan parameter dari config.py."""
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

    eff_temp = (
        float(GENERATOR_CONFIG["temperature"])
        if temperature is None
        else float(temperature)
    )
    eff_max_tokens = (
        int(GENERATOR_CONFIG["max_tokens"])
        if max_tokens is None
        else int(max_tokens)
    )
    eff_seed = GENERATOR_CONFIG.get("seed") if seed is None else seed

    kwargs: dict = {
        "model": resolved_model,
        "temperature": eff_temp,
        "max_tokens": eff_max_tokens,
        "api_key": effective_key,
        "base_url": effective_url,
        "default_headers": {"ngrok-skip-browser-warning": "true"},
    }
    if eff_seed is not None:
        kwargs["seed"] = int(eff_seed)

    return ChatOpenAI(**kwargs)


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
    temperature: float | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
):
    """Bangun instance ChatOpenAI (vLLM) dan LangChain Agent."""
    llm = get_llm(
        model=model,
        temperature=temperature,
        base_url=base_url,
        api_key=api_key,
        max_tokens=max_tokens,
        seed=seed,
    )
    mcp_tools = await load_mcp_tools(server_script=server_script)
    tools = [*ALL_GRAPH_TOOLS, *mcp_tools]
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )
    return llm, agent


def _llm_meta(llm: ChatOpenAI) -> tuple[str, float, int | None, int | None]:
    model_name = getattr(llm, "model_name", None) or getattr(llm, "model", "unknown")
    temp = float(getattr(llm, "temperature", GENERATOR_CONFIG["temperature"]))
    max_tok = getattr(llm, "max_tokens", None)
    seed_val = getattr(llm, "seed", None)
    return str(model_name), temp, max_tok, seed_val


def _collect_agent_usage(
    llm: ChatOpenAI,
    full_messages: list[BaseMessage],
    prev_len: int,
    system_prompt: str,
    qid: str | None = None,
) -> tuple[dict, list[dict]]:
    """Jumlahkan token dari seluruh panggilan AIMessage dalam 1 giliran agent."""
    model_name, temp, max_tok, seed_val = _llm_meta(llm)
    total_in = 0
    total_out = 0
    n_calls = 0
    sources: set[str] = set()
    call_logs: list[dict] = []

    for idx in range(prev_len, len(full_messages)):
        msg = full_messages[idx]
        if not isinstance(msg, AIMessage):
            continue
        n_calls += 1
        in_tok, out_tok, src = extract_langchain_usage(msg)
        if in_tok is None or out_tok is None:
            context_msgs = [SystemMessage(content=system_prompt), *full_messages[:idx]]
            in_tok = count_messages_tokens(context_msgs)
            raw_out = msg.content if isinstance(msg.content, str) else str(msg.content)
            out_tok = count_text_tokens(raw_out)
            if getattr(msg, "tool_calls", None):
                out_tok += count_text_tokens(str(msg.tool_calls))
            src = "tiktoken"

        actual_model = (
            (msg.response_metadata or {}).get("model_name")
            if isinstance(getattr(msg, "response_metadata", None), dict)
            else None
        ) or model_name
        total_in += int(in_tok)
        total_out += int(out_tok)
        sources.add(src)
        role = "agent_tool_call" if getattr(msg, "tool_calls", None) else "agent_generator"
        call_logs.append(
            build_call_log_entry(
                qid=qid,
                config_name="with_graphrag",
                role=role,
                model=str(actual_model),
                temperature=temp,
                max_tokens=max_tok,
                seed=seed_val,
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                token_source=src,
            )
        )

    token_source = (
        next(iter(sources))
        if len(sources) == 1
        else ("mixed" if sources else "none")
    )
    usage = {
        "input_tokens": total_in,
        "output_tokens": total_out,
        "total_tokens": total_in + total_out,
        "n_calls": n_calls,
        "token_source": token_source,
        "mode": "agent",
    }
    return usage, call_logs


async def _fallback_graph_rag_turn(
    llm: ChatOpenAI,
    user_input: str,
    history: list,
    system_prompt: str,
    qid: str | None = None,
) -> tuple[list, str, list[dict], dict, list[dict]]:
    """Fallback GraphRAG (1-hop maupun 2-3 hop) jika vLLM dijalankan tanpa --enable-auto-tool-choice."""
    model_name, temp, max_tok, seed_val = _llm_meta(llm)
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
    plan_in, plan_out, plan_src = extract_langchain_usage(plan_resp)
    if plan_in is None or plan_out is None:
        plan_in = count_messages_tokens(extract_messages)
        plan_out = count_text_tokens(str(plan_resp.content or ""))
        plan_src = "tiktoken"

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

    gen_messages = [SystemMessage(content=system_prompt), *history, HumanMessage(content=augmented_user)]
    response = await llm.ainvoke(gen_messages)
    gen_in, gen_out, gen_src = extract_langchain_usage(response)
    if gen_in is None or gen_out is None:
        gen_in = count_messages_tokens(gen_messages)
        gen_out = count_text_tokens(str(response.content or ""))
        gen_src = "tiktoken"

    answer = extract_text(response)
    new_history = [*history, HumanMessage(content=user_input), response]

    sources = {plan_src, gen_src}
    usage = {
        "input_tokens": int(plan_in) + int(gen_in),
        "output_tokens": int(plan_out) + int(gen_out),
        "total_tokens": int(plan_in) + int(gen_in) + int(plan_out) + int(gen_out),
        "n_calls": 2,
        "token_source": next(iter(sources)) if len(sources) == 1 else "mixed",
        "mode": "fallback",
    }
    call_logs = [
        build_call_log_entry(
            qid=qid,
            config_name="with_graphrag",
            role="fallback_router",
            model=model_name,
            temperature=temp,
            max_tokens=max_tok,
            seed=seed_val,
            prompt_tokens=plan_in,
            completion_tokens=plan_out,
            token_source=plan_src,
        ),
        build_call_log_entry(
            qid=qid,
            config_name="with_graphrag",
            role="fallback_generator",
            model=model_name,
            temperature=temp,
            max_tokens=max_tok,
            seed=seed_val,
            prompt_tokens=gen_in,
            completion_tokens=gen_out,
            token_source=gen_src,
        ),
    ]
    return new_history, answer, tool_traces, usage, call_logs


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


async def run_chat_turn_with_usage(
    llm: ChatOpenAI,
    agent,
    user_input: str,
    history: list,
    tools_supported: bool = True,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    qid: str | None = None,
) -> tuple[list, str, list[dict], bool, dict, list[dict]]:
    """
    Proses 1 giliran pesan dan kembalikan token usage + log panggilan LLM:
    (new_history, answer, tool_traces, tools_supported, usage, call_logs)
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
            usage, call_logs = _collect_agent_usage(
                llm=llm,
                full_messages=new_history,
                prev_len=prev_len,
                system_prompt=system_prompt,
                qid=qid,
            )
            return new_history, answer, traces, True, usage, call_logs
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
                new_history, answer, traces, usage, call_logs = await _fallback_graph_rag_turn(
                    llm=llm,
                    user_input=user_input,
                    history=history,
                    system_prompt=system_prompt,
                    qid=qid,
                )
                return new_history, answer, traces, False, usage, call_logs
            raise

    new_history, answer, traces, usage, call_logs = await _fallback_graph_rag_turn(
        llm=llm,
        user_input=user_input,
        history=history,
        system_prompt=system_prompt,
        qid=qid,
    )
    return new_history, answer, traces, False, usage, call_logs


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
    new_history, answer, traces, supported, _, _ = await run_chat_turn_with_usage(
        llm=llm,
        agent=agent,
        user_input=user_input,
        history=history,
        tools_supported=tools_supported,
        system_prompt=system_prompt,
    )
    return new_history, answer, traces, supported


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
