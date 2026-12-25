import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from baseline_llm import ask_baseline_llm
from config import DEFAULT_SYSTEM_PROMPT, OPENAI_BASE_URL
from llm import build_agent, run_chat_turn


def count_tokens(text: str) -> int:
    return len(text.split()) if text else 0


async def run_evaluation(questions_file: str = "json_data/eval_questions.json", output_json: str = "json_data/eval_results.json") -> None:
    questions = json.loads(Path(questions_file).read_text(encoding="utf-8"))
    llm, agent = await build_agent(system_prompt=DEFAULT_SYSTEM_PROMPT)
    active_model = llm.model_name
    tools_supported = True
    eval_items = []
    token_rows = []

    for idx, q in enumerate(questions, start=1):
        qid = q.get("id", f"Q{idx}")
        category = q.get("category", "-")
        question_text = q["question"]

        t0 = time.perf_counter()
        baseline_answer = ask_baseline_llm(question=question_text, model=active_model)
        baseline_sec = round(time.perf_counter() - t0, 2)

        t1 = time.perf_counter()
        _, graphrag_answer, traces, tools_supported = await run_chat_turn(llm=llm, agent=agent, user_input=question_text, history=[], tools_supported=tools_supported, system_prompt=DEFAULT_SYSTEM_PROMPT)
        graphrag_sec = round(time.perf_counter() - t1, 2)

        masuk_tanpa = count_tokens(question_text)
        keluar_tanpa = count_tokens(baseline_answer)
        total_tanpa = masuk_tanpa + keluar_tanpa

        masuk_dengan = count_tokens(question_text)
        keluar_dengan = count_tokens(graphrag_answer)
        total_dengan = masuk_dengan + keluar_dengan

        selisih_persen = round(((total_dengan - total_tanpa) / total_tanpa) * 100, 2) if total_tanpa > 0 else 0.0

        token_stat = {"no": idx, "masuk_tanpa": masuk_tanpa, "keluar_tanpa": keluar_tanpa, "total_tanpa": total_tanpa, "masuk_dengan": masuk_dengan, "keluar_dengan": keluar_dengan, "total_dengan": total_dengan, "selisih_persen": selisih_persen}
        token_rows.append(token_stat)

        eval_items.append({"no": idx, "id": qid, "category": category, "question": question_text, "without_graphrag": {"answer": baseline_answer, "latency_sec": baseline_sec, "masuk_token": masuk_tanpa, "keluar_token": keluar_tanpa, "total_token": total_tanpa}, "with_graphrag": {"answer": graphrag_answer, "latency_sec": graphrag_sec, "masuk_token": masuk_dengan, "keluar_token": keluar_dengan, "total_token": total_dengan, "graph_traces": traces}, "selisih_token_persen": selisih_persen})
        print(f"[{idx}/{len(questions)}] {qid} selesai | Tanpa: {total_tanpa} token ({baseline_sec}s) | Dengan: {total_dengan} token ({graphrag_sec}s) | Selisih: {selisih_persen}%")

    n = len(token_rows) or 1
    rata_rata = {"masuk_tanpa": round(sum(r["masuk_tanpa"] for r in token_rows) / n, 2), "keluar_tanpa": round(sum(r["keluar_tanpa"] for r in token_rows) / n, 2), "total_tanpa": round(sum(r["total_tanpa"] for r in token_rows) / n, 2), "masuk_dengan": round(sum(r["masuk_dengan"] for r in token_rows) / n, 2), "keluar_dengan": round(sum(r["keluar_dengan"] for r in token_rows) / n, 2), "total_dengan": round(sum(r["total_dengan"] for r in token_rows) / n, 2), "selisih_persen": round(sum(r["selisih_persen"] for r in token_rows) / n, 2)}

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"evaluated_at": datetime.now().isoformat(timespec="seconds"), "endpoint": OPENAI_BASE_URL, "model": active_model, "tabel_token": {"per_pertanyaan": token_rows, "rata_rata": rata_rata}, "results": eval_items}
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Hasil evaluasi tersimpan di: {out_path.resolve()}")


if __name__ == "__main__":
    asyncio.run(run_evaluation())
