import json
import re
from datetime import datetime
from pathlib import Path
from openai import OpenAI
from config import LLM_JUDGE_URL, OPENAI_API_KEY
from llm import detect_vllm_model, strip_thinking

JUDGE_SYSTEM_PROMPT = 'Anda adalah penilai. Nilai apakah JAWABAN MODEL setara maknanya dengan salah satu JAWABAN EMAS untuk PERTANYAAN. Aturan: sinonim, terjemahan Bahasa Indonesia-Inggris, singkatan, dan perbedaan format penulisan dianggap benar; agak longgarkan penilaian (tetap anggap benar selama poin inti sesuai dengan JAWABAN EMAS) apabila model menyatakan bahwa sebagian hasil/terapi/efek samping tidak tercatat atau tidak ada di data sesuai konteks JAWABAN EMAS; namun jawaban yang melenceng, salah, atau menambah fakta yang tidak ada/bertentangan dengan JAWABAN EMAS dianggap salah. Khusus jika MODE adalah "Dengan GraphRAG" dan JAWABAN MODEL masih menambahkan klaim penyakit/obat/gen/efek samping yang tidak ada di JAWABAN EMAS (Ground Truth), nilai sebagai "salah" dan nyatakan secara eksplisit di dalam reason bahwa GraphRAG masih mau memberi halusinasi karena menambahkan hal yang tidak ada di Ground Truth. Jangan menilai gaya bahasa. Keluaran hanya JSON: {"verdict": "benar" | "salah", "reason": "satu kalimat"}'


def normalize_em(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()) if text else ""


def compute_em(model_answer: str, gold_answers: list[str]) -> int:
    pred = normalize_em(model_answer)
    return 1 if (pred and any(pred == normalize_em(g) for g in gold_answers)) else 0


def judge_single_answer(client: OpenAI, judge_model: str, mode_label: str, question: str, gold_answers: list[str], model_answer: str) -> dict:
    gold_formatted = "\n--- ATAU ---\n".join(gold_answers)
    user_prompt = f"MODE: {mode_label}\nPERTANYAAN: {question}\nJAWABAN EMAS:\n{gold_formatted}\nJAWABAN MODEL:\n{model_answer}"
    resp = client.chat.completions.create(model=judge_model, messages=[{"role": "system", "content": JUDGE_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}], temperature=0.0, max_tokens=512)
    cleaned = strip_thinking(resp.choices[0].message.content or "")
    v_match = re.search(r'"verdict"\s*:\s*"(benar|salah)"', cleaned, flags=re.IGNORECASE)
    verdict = v_match.group(1).lower() if v_match else ("benar" if '"benar"' in cleaned.lower() else "salah")
    r_match = re.search(r'"reason"\s*:\s*"(.*?)"\s*[,}]', cleaned, flags=re.DOTALL)
    reason = r_match.group(1).strip() if r_match else cleaned.replace("\n", " ").strip()
    acc = 1 if verdict == "benar" else 0
    em = compute_em(model_answer, gold_answers)
    hallucination = ("halusinasi" in reason.lower()) or (mode_label == "Dengan GraphRAG" and verdict == "salah" and ("tidak ada" in reason.lower() or "menambah" in reason.lower()))
    return {"verdict": verdict, "acc": acc, "em": em, "hallucination": hallucination, "reason": reason}


def run_judge(questions_file: str = "json_data/eval_questions.json", eval_results_file: str = "json_data/eval_results.json", output_file: str = "json_data/judge_results.json") -> None:
    if not LLM_JUDGE_URL:
        raise RuntimeError("LLM_JUDGE_URL belum diisi di file .env.")

    judge_model = detect_vllm_model(LLM_JUDGE_URL, OPENAI_API_KEY)
    client = OpenAI(base_url=LLM_JUDGE_URL, api_key=OPENAI_API_KEY, timeout=120, default_headers={"ngrok-skip-browser-warning": "true"})

    questions_data = json.loads(Path(questions_file).read_text(encoding="utf-8"))
    gold_by_id = {item["id"]: item.get("gold_answers", []) for item in questions_data}
    eval_data = json.loads(Path(eval_results_file).read_text(encoding="utf-8"))

    judged_items = []
    for idx, item in enumerate(eval_data["results"], start=1):
        qid = item["id"]
        question = item["question"]
        golds = gold_by_id.get(qid, [])
        ans_without = item["without_graphrag"]["answer"]
        ans_with = item["with_graphrag"]["answer"]

        eval_without = judge_single_answer(client=client, judge_model=judge_model, mode_label="Tanpa GraphRAG", question=question, gold_answers=golds, model_answer=ans_without)
        eval_with = judge_single_answer(client=client, judge_model=judge_model, mode_label="Dengan GraphRAG", question=question, gold_answers=golds, model_answer=ans_with)

        judged_items.append({"no": idx, "id": qid, "category": item.get("category", "-"), "question": question, "gold_answers": golds, "without_graphrag": {"answer": ans_without, "verdict": eval_without["verdict"], "acc": eval_without["acc"], "em": eval_without["em"], "reason": eval_without["reason"]}, "with_graphrag": {"answer": ans_with, "verdict": eval_with["verdict"], "acc": eval_with["acc"], "em": eval_with["em"], "hallucination": eval_with["hallucination"], "reason": eval_with["reason"]}})
        print(f"[{idx}/{len(eval_data['results'])}] {qid} | Tanpa GraphRAG -> ACC:{eval_without['acc']} EM:{eval_without['em']} ({eval_without['verdict']}) | Dengan GraphRAG -> ACC:{eval_with['acc']} EM:{eval_with['em']} ({eval_with['verdict']}, Halusinasi:{eval_with['hallucination']})")

    total = len(judged_items) or 1
    summary = {"without_graphrag": {"acc_percent": round(sum(x["without_graphrag"]["acc"] for x in judged_items) / total * 100, 2), "em_percent": round(sum(x["without_graphrag"]["em"] for x in judged_items) / total * 100, 2), "benar_count": sum(x["without_graphrag"]["acc"] for x in judged_items), "total_questions": len(judged_items)}, "with_graphrag": {"acc_percent": round(sum(x["with_graphrag"]["acc"] for x in judged_items) / total * 100, 2), "em_percent": round(sum(x["with_graphrag"]["em"] for x in judged_items) / total * 100, 2), "benar_count": sum(x["with_graphrag"]["acc"] for x in judged_items), "hallucination_count": sum(1 for x in judged_items if x["with_graphrag"]["hallucination"]), "total_questions": len(judged_items)}}

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"judged_at": datetime.now().isoformat(timespec="seconds"), "judge_endpoint": LLM_JUDGE_URL, "judge_model": judge_model, "evaluated_model": eval_data.get("model", ""), "summary": summary, "results": judged_items}
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Hasil LLM-as-a-Judge tersimpan di: {out_path.resolve()}")


if __name__ == "__main__":
    run_judge()
