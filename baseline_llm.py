from openai import OpenAI
from config import LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL
from llm import detect_vllm_model, strip_thinking

DEFAULT_BASELINE_URL = OPENAI_BASE_URL or "https://8099-136-87-103-234.ngrok-free.app/v1"
DEFAULT_BASELINE_KEY = OPENAI_API_KEY or "Noblesse12"

BASELINE_SYSTEM_PROMPT = (
    "You're a Biomedic Expert who helps analyze biomedical concepts "
    "(Gene, Compound, Disease, SideEffect). "
    "ATURAN OUTPUT KE USER: "
    "Jawab secara akurat berdasarkan pengetahuan biomedis dan jangan mengarang fakta. "
    "Selalu jawab dalam Bahasa Indonesia yang jelas dalam bentuk paragraf. "
    "Jika menyebutkan nama entitas medis, obat generik, penyakit, atau simbol gen "
    "dalam Bahasa Inggris (seperti Acetylsalicylic acid, Acetaminophen, diabetes mellitus, "
    "PTGS2, atau EGFR), tampilkan namanya dengan jelas dan sertakan artinya dalam Bahasa Indonesia."
)


def get_baseline_client_and_model(
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[OpenAI, str]:
    resolved_url = base_url or DEFAULT_BASELINE_URL
    resolved_key = api_key or DEFAULT_BASELINE_KEY
    requested_model = (model or LLM_MODEL or "Qwen/Qwen3-8B-AWQ").strip()

    if requested_model.lower() == "auto":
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


def ask_baseline_llm(
    question: str,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> str:
    """Jalankan 1 pertanyaan pada LLM murni TANPA GraphRAG (dipakai oleh evaluate.py)."""
    client, resolved_model = get_baseline_client_and_model(
        base_url=base_url,
        api_key=api_key,
        model=model,
    )
    resp = client.chat.completions.create(
        model=resolved_model,
        messages=[
            {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        stream=False,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    content = resp.choices[0].message.content or ""
    return strip_thinking(content)


def run_baseline_chat() -> None:
    """Sesi chat interaktif streaming LLM Tanpa GraphRAG."""
    client, resolved_model = get_baseline_client_and_model()
    messages = [{"role": "system", "content": BASELINE_SYSTEM_PROMPT}]

    print("=== Mode Baseline: LLM Tanpa GraphRAG ===")
    print(f"Endpoint : {client.base_url}")
    print(f"Model    : {resolved_model}")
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
            stream = client.chat.completions.create(
                model=resolved_model,
                messages=messages,
                stream=True,
                temperature=0.7,
                max_tokens=1024,
            )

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
            messages.append({"role": "assistant", "content": reply})

        except Exception as e:
            print(f"\nError: {type(e).__name__}: {e}\n")
            messages.pop()


if __name__ == "__main__":
    run_baseline_chat()
