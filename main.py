import asyncio
import sys

from configs.config import DEFAULT_SYSTEM_PROMPT, OPENAI_BASE_URL
from src.llm import build_agent, run_chat_turn


async def chat_session(
    initial_query: str | None = None,
    server_script: str = "server.py",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> None:
    """Sesi chat interaktif CLI berkelanjutan (menyimpan riwayat percakapan) sampai Ctrl+C."""
    llm, agent = await build_agent(
        server_script=server_script,
        system_prompt=system_prompt,
    )
    history: list = []
    tools_supported = True

    print("=== Sesi Chat Biomedis Hetionet (vLLM) ===")
    print(f"Endpoint    : {OPENAI_BASE_URL}")
    print(f"Model aktif : {llm.model_name}")
    print("Ketik '/reset' untuk menghapus riwayat sesi, atau tekan Ctrl+C untuk keluar.")

    pending_query = initial_query

    while True:
        if pending_query is not None:
            user_input = pending_query.strip()
            pending_query = None
            print(f"\nAnda: {user_input}")
        else:
            user_input = input("\nAnda: ").strip()

        if not user_input:
            continue

        if user_input.lower() in {"/reset", "/clear"}:
            history.clear()
            print("[Sesi direset]")
            continue

        try:
            prev_supported = tools_supported
            history, answer, _, tools_supported = await run_chat_turn(
                llm=llm,
                agent=agent,
                user_input=user_input,
                history=history,
                tools_supported=tools_supported,
                system_prompt=system_prompt,
            )
            if prev_supported and not tools_supported:
                print(
                    "[Info] Server vLLM tidak menyalakan --enable-auto-tool-choice; "
                    "otomatis beralih ke mode GraphRAG Neo4j langsung."
                )
            print(f"\nAsisten:\n{answer}")
        except Exception as err:
            print(f"\n[Error saat memproses pesan] {err}")


def main() -> None:
    first_query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None
    try:
        asyncio.run(chat_session(initial_query=first_query))
    except (KeyboardInterrupt, EOFError):
        print("\n\nSesi selesai. Sampai jumpa!")
    except RuntimeError as err:
        print(f"[Konfigurasi diperlukan] {err}")


if __name__ == "__main__":
    main()
