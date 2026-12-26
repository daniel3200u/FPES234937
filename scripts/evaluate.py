import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import (
    BASE_SYSTEM_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    EVAL_CONFIG,
    GENERATOR_CONFIG,
    OPENAI_BASE_URL,
    prompt_sha256,
)
from src.baseline_llm import ask_baseline_llm_with_usage
from src.llm import append_call_logs, build_agent, run_chat_turn_with_usage


def compute_token_summary(token_rows: list[dict]) -> dict:
    """Hitung rata-rata token atas seluruh pertanyaan dan selisih persentase overhead."""
    n = len(token_rows) or 1
    avg_in_no = round(sum(r["masuk_tanpa"] for r in token_rows) / n, 2)
    avg_out_no = round(sum(r["keluar_tanpa"] for r in token_rows) / n, 2)
    avg_tot_no = round(sum(r["total_tanpa"] for r in token_rows) / n, 2)
    avg_in_yes = round(sum(r["masuk_dengan"] for r in token_rows) / n, 2)
    avg_out_yes = round(sum(r["keluar_dengan"] for r in token_rows) / n, 2)
    avg_tot_yes = round(sum(r["total_dengan"] for r in token_rows) / n, 2)
    avg_diff_pct = (
        round(((avg_tot_yes - avg_tot_no) / avg_tot_no) * 100, 2)
        if avg_tot_no > 0
        else 0.0
    )
    return {
        "masuk_tanpa": avg_in_no,
        "keluar_tanpa": avg_out_no,
        "total_tanpa": avg_tot_no,
        "masuk_dengan": avg_in_yes,
        "keluar_dengan": avg_out_yes,
        "total_dengan": avg_tot_yes,
        "selisih_persen": avg_diff_pct,
    }


async def run_evaluation(
    questions_file: str = EVAL_CONFIG["questions_file"],
    output_json: str = EVAL_CONFIG["results_file"],
    calls_log_file: str = EVAL_CONFIG["calls_log_file"],
) -> None:
    questions = json.loads(Path(questions_file).read_text(encoding="utf-8"))

    # Parameter dekoding IDENTIK dari config.py untuk kedua konfigurasi
    temp = float(GENERATOR_CONFIG["temperature"])
    max_tokens = int(GENERATOR_CONFIG["max_tokens"])
    seed = GENERATOR_CONFIG.get("seed")

    llm, agent = await build_agent(
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        temperature=temp,
        max_tokens=max_tokens,
        seed=seed,
    )
    active_model = llm.model_name
    tools_supported = True
    eval_items = []
    token_rows = []
    token_sources: set[str] = set()

    # Reset log panggilan untuk sesi evaluasi baru
    log_path = Path(calls_log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")

    for idx, q in enumerate(questions, start=1):
        qid = q.get("id", f"Q{idx}")
        category = q.get("category", "-")
        question_text = q["question"]

        t0 = time.perf_counter()
        baseline_answer, base_usage, base_logs = ask_baseline_llm_with_usage(
            question=question_text,
            model=active_model,
            temperature=temp,
            max_tokens=max_tokens,
            seed=seed,
            qid=qid,
        )
        baseline_sec = round(time.perf_counter() - t0, 2)
        append_call_logs(log_path, base_logs)

        t1 = time.perf_counter()
        _, graphrag_answer, traces, tools_supported, rag_usage, rag_logs = (
            await run_chat_turn_with_usage(
                llm=llm,
                agent=agent,
                user_input=question_text,
                history=[],
                tools_supported=tools_supported,
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                qid=qid,
            )
        )
        graphrag_sec = round(time.perf_counter() - t1, 2)
        append_call_logs(log_path, rag_logs)

        masuk_tanpa = int(base_usage["input_tokens"])
        keluar_tanpa = int(base_usage["output_tokens"])
        total_tanpa = int(base_usage["total_tokens"])

        masuk_dengan = int(rag_usage["input_tokens"])
        keluar_dengan = int(rag_usage["output_tokens"])
        total_dengan = int(rag_usage["total_tokens"])

        token_sources.add(base_usage["token_source"])
        token_sources.add(rag_usage["token_source"])

        selisih_persen = (
            round(((total_dengan - total_tanpa) / total_tanpa) * 100, 2)
            if total_tanpa > 0
            else 0.0
        )

        token_stat = {
            "no": idx,
            "id": qid,
            "masuk_tanpa": masuk_tanpa,
            "keluar_tanpa": keluar_tanpa,
            "total_tanpa": total_tanpa,
            "masuk_dengan": masuk_dengan,
            "keluar_dengan": keluar_dengan,
            "total_dengan": total_dengan,
            "selisih_persen": selisih_persen,
        }
        token_rows.append(token_stat)

        eval_items.append(
            {
                "no": idx,
                "id": qid,
                "category": category,
                "question": question_text,
                "without_graphrag": {
                    "answer": baseline_answer,
                    "latency_sec": baseline_sec,
                    "masuk_token": masuk_tanpa,
                    "keluar_token": keluar_tanpa,
                    "total_token": total_tanpa,
                    "n_calls": base_usage["n_calls"],
                    "token_source": base_usage["token_source"],
                },
                "with_graphrag": {
                    "answer": graphrag_answer,
                    "latency_sec": graphrag_sec,
                    "masuk_token": masuk_dengan,
                    "keluar_token": keluar_dengan,
                    "total_token": total_dengan,
                    "n_calls": rag_usage["n_calls"],
                    "token_source": rag_usage["token_source"],
                    "mode": rag_usage.get("mode", "agent"),
                    "graph_traces": traces,
                },
                "selisih_token_persen": selisih_persen,
            }
        )
        print(
            f"[{idx}/{len(questions)}] {qid} selesai | "
            f"Tanpa: {masuk_tanpa}+{keluar_tanpa}={total_tanpa} ({baseline_sec}s) | "
            f"Dengan: {masuk_dengan}+{keluar_dengan}={total_dengan} ({graphrag_sec}s) | "
            f"Selisih: {selisih_persen:+.2f}%"
        )

    rata_rata = compute_token_summary(token_rows)

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "endpoint": OPENAI_BASE_URL,
        "model": active_model,
        "decoding_params": {
            "temperature": temp,
            "max_tokens": max_tokens,
            "seed": seed,
        },
        "prompt_sha256": {
            "base_system_prompt": prompt_sha256(BASE_SYSTEM_PROMPT),
            "default_system_prompt": prompt_sha256(DEFAULT_SYSTEM_PROMPT),
        },
        "token_source": (
            next(iter(token_sources)) if len(token_sources) == 1 else sorted(token_sources)
        ),
        "calls_log_file": str(calls_log_file),
        "tabel_token": {
            "per_pertanyaan": token_rows,
            "rata_rata": rata_rata,
        },
        "results": eval_items,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Hasil evaluasi tersimpan di: {out_path.resolve()}")
    print(f"Log panggilan tersimpan di : {log_path.resolve()}")


if __name__ == "__main__":
    asyncio.run(run_evaluation())
