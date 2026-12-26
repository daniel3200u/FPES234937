import sys
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI

from configs.config import (
    BASE_SYSTEM_PROMPT,
    GENERATOR_CONFIG,
    LLM_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
)
from src.llm import (
    build_call_log_entry,
    count_messages_tokens,
    count_text_tokens,
    detect_vllm_model,
    extract_openai_usage,
    strip_thinking,
)

# Alias kompatibilitas: menggunakan BASE_SYSTEM_PROMPT yang identik dengan konfigurasi GraphRAG
BASELINE_SYSTEM_PROMPT = BASE_SYSTEM_PROMPT


def get_baseline_client_and_model(
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[OpenAI, str]:
    resolved_url = base_url or OPENAI_BASE_URL
    resolved_key = api_key or OPENAI_API_KEY
    if not resolved_url:
        raise RuntimeError("OPENAI_BASE_URL belum diset di file .env.")
    requested_model = (model or LLM_MODEL).strip()

    if not requested_model or requested_model.lower() == "auto":
        resolved_model = detect_vllm_model(resolved_url, resolved_key)
    else:
        resolved_model = requested_model

    client = OpenAI(
        base_url=resolved_url,
        api_key=resolved_key,
        timeout=120,
        default_headers={"ngrok-skip-browser-warning": "true"},
    )
    return client, resolved_model


def ask_baseline_llm_with_usage(
    question: str,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    qid: str | None = None,
    system_prompt: str = BASELINE_SYSTEM_PROMPT,
) -> tuple[str, dict, list[dict]]:
    """
    Jalankan 1 pertanyaan pada LLM murni TANPA GraphRAG dengan parameter dekoding
    identik dengan GraphRAG (config.py), mengembalikan (answer, usage, call_logs).
    """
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

    client, resolved_model = get_baseline_client_and_model(
        base_url=base_url,
        api_key=api_key,
        model=model,
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]

    kwargs: dict = {
        "model": resolved_model,
        "messages": messages,
        "stream": False,
        "temperature": eff_temp,
        "max_tokens": eff_max_tokens,
    }
    if eff_seed is not None:
        kwargs["seed"] = int(eff_seed)

    resp = client.chat.completions.create(**kwargs)
    raw_content = resp.choices[0].message.content or ""
    answer = strip_thinking(raw_content)

    p_tok, c_tok, src = extract_openai_usage(resp)
    if p_tok is None or c_tok is None:
        p_tok = count_messages_tokens(messages)
        c_tok = count_text_tokens(raw_content)
        src = "tiktoken"

    actual_model = getattr(resp, "model", None) or resolved_model
    usage = {
        "input_tokens": int(p_tok),
        "output_tokens": int(c_tok),
        "total_tokens": int(p_tok) + int(c_tok),
        "n_calls": 1,
        "token_source": src,
        "model": actual_model,
    }
    call_logs = [
        build_call_log_entry(
            qid=qid,
            config_name="without_graphrag",
            role="generator",
            model=actual_model,
            temperature=eff_temp,
            max_tokens=eff_max_tokens,
            seed=eff_seed,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            token_source=src,
        )
    ]
    return answer, usage, call_logs


def ask_baseline_llm(
    question: str,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
) -> str:
    """Jalankan 1 pertanyaan pada LLM murni TANPA GraphRAG (mengembalikan teks jawaban saja)."""
    answer, _, _ = ask_baseline_llm_with_usage(
        question=question,
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
    )
    return answer


def run_baseline_chat() -> None:
    """Sesi chat interaktif streaming LLM Tanpa GraphRAG."""
    client, resolved_model = get_baseline_client_and_model()
    eff_temp = float(GENERATOR_CONFIG["temperature"])
    eff_max_tokens = int(GENERATOR_CONFIG["max_tokens"])
    eff_seed = GENERATOR_CONFIG.get("seed")
    messages = [{"role": "system", "content": BASELINE_SYSTEM_PROMPT}]

    print("=== Mode Baseline: LLM Tanpa GraphRAG ===")
    print(f"Endpoint    : {client.base_url}")
    print(f"Model       : {resolved_model}")
    print(f"Temperature : {eff_temp} | Max tokens: {eff_max_tokens} | Seed: {eff_seed}")
    print("Chat dimulai. Ketik 'exit' untuk keluar atau 'clear' untuk reset.\n")

    while True:
        try:
            user_input = input("Kamu: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nKeluar.")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            break

        if user_input.lower() == "clear":
            messages[:] = [{"role": "system", "content": BASELINE_SYSTEM_PROMPT}]
            print("Riwayat chat direset.\n")
            continue

        messages.append({"role": "user", "content": user_input})

        try:
            kwargs: dict = {
                "model": resolved_model,
                "messages": messages,
                "stream": True,
                "temperature": eff_temp,
                "max_tokens": eff_max_tokens,
            }
            if eff_seed is not None:
                kwargs["seed"] = int(eff_seed)

            stream = client.chat.completions.create(**kwargs)

            print("AI: ", end="", flush=True)
            reply = ""

            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
                    reply += delta

            print("\n")
            messages.append({"role": "assistant", "content": strip_thinking(reply)})

        except Exception as e:
            print(f"\nError: {type(e).__name__}: {e}\n")
            messages.pop()


if __name__ == "__main__":
    run_baseline_chat()
