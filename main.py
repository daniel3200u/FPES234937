import asyncio
import sys
from langchain_core.messages import HumanMessage, SystemMessage

from config import DEFAULT_SYSTEM_PROMPT
from llm import build_agent, extract_text


async def chat_session(
    initial_query: str | None = None,
    server_script: str = "server.py",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> None:
    """Sesi chat interaktif berkelanjutan (menyimpan riwayat percakapan) sampai Ctrl+C."""
    llm, agent = await build_agent(
        server_script=server_script,
        system_prompt=system_prompt,
    )
    history: list = []
    tools_supported = True
    active_model = getattr(llm, "model", None) or getattr(llm, "model_name", "unknown")

    print("=== Sesi Chat Biomedis Hetionet ===")
    print(f"Model aktif : {active_model}")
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

        turn_messages = [*history, HumanMessage(content=user_input)]

        try:
            if tools_supported:
                try:
                    result = await agent.ainvoke({"messages": turn_messages})
                    history = list(result["messages"])
                    answer = extract_text(history[-1])
                except Exception as tool_err:
                    err_text = str(tool_err).lower()
                    if "tool" in err_text and (
                        "support" in err_text or "endpoint" in err_text or "400" in err_text
                    ):
                        print(
                            "[Info] Model ini tidak mendukung tool-calling; "
                            "beralih ke mode chat biasa untuk sesi ini."
                        )
                        tools_supported = False
                        response = await llm.ainvoke(
                            [SystemMessage(content=system_prompt), *turn_messages]
                        )
                        history = [*turn_messages, response]
                        answer = extract_text(response)
                    else:
                        raise
            else:
                response = await llm.ainvoke(
                    [SystemMessage(content=system_prompt), *turn_messages]
                )
                history = [*turn_messages, response]
                answer = extract_text(response)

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
