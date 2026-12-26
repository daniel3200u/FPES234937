import argparse
import csv
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI

from configs.config import (
    EVAL_CONFIG,
    JUDGE_CONFIG,
    JUDGE_SYSTEM_PROMPT,
    LLM_JUDGE_URL,
    OPENAI_API_KEY,
    prompt_sha256,
)
from src.llm import (
    append_call_logs,
    build_call_log_entry,
    count_messages_tokens,
    count_text_tokens,
    detect_vllm_model,
    extract_openai_usage,
    strip_thinking,
)


def normalize_em(text: str) -> str:
    """
    Normalisasi jawaban mengikuti praktik SQuAD (Rajpurkar et al., 2016):
    huruf kecil -> hapus tanda baca -> hapus artikel (a, an, the) -> rapikan spasi.
    """
    if not text:
        return ""
    lowered = text.lower()
    no_punct = re.sub(r"[^a-z0-9\s]", " ", lowered)
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punct)
    return " ".join(no_articles.split())


def compute_em(model_answer: str, gold_answers: list[str]) -> int:
    """Bernilai 1 bila jawaban setelah normalisasi sama persis dengan salah satu jawaban emas, selain itu 0."""
    pred = normalize_em(model_answer)
    return 1 if (pred and any(pred == normalize_em(g) for g in gold_answers)) else 0


def build_judge_user_prompt(
    question: str,
    gold_answers: list[str],
    model_answer: str,
) -> str:
    """Bangun pesan user untuk judge secara BUTA (tanpa identitas konfigurasi/MODE)."""
    gold_formatted = "\n--- ATAU ---\n".join(gold_answers)
    return (
        f"PERTANYAAN: {question}\n"
        f"JAWABAN EMAS:\n{gold_formatted}\n"
        f"JAWABAN MODEL:\n{model_answer}"
    )


def parse_judge_json(raw_text: str) -> tuple[str, str]:
    """Ekstrak verdict ('benar'|'salah') dan reason dari keluaran JSON LLM judge."""
    cleaned = strip_thinking(raw_text or "")
    json_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            verdict_raw = str(parsed.get("verdict", "")).strip().lower()
            reason_raw = str(parsed.get("reason", "")).strip()
            if verdict_raw in {"benar", "salah"}:
                return verdict_raw, reason_raw or cleaned.replace("\n", " ").strip()
        except json.JSONDecodeError:
            pass

    v_match = re.search(r'"verdict"\s*:\s*"(benar|salah)"', cleaned, flags=re.IGNORECASE)
    verdict = v_match.group(1).lower() if v_match else ("benar" if '"benar"' in cleaned.lower() else "salah")
    r_match = re.search(r'"reason"\s*:\s*"(.*?)"\s*[,}]', cleaned, flags=re.DOTALL)
    reason = r_match.group(1).strip() if r_match else cleaned.replace("\n", " ").strip()
    return verdict, reason


def build_blind_eval_queue(
    eval_results: list[dict],
    gold_by_id: dict[str, list[str]],
    shuffle_seed: int = 42,
) -> list[dict]:
    """
    Susun antrean penilaian buta (tanpa label konfigurasi) untuk seluruh pertanyaan x 2 konfigurasi,
    lalu acak urutannya secara deterministik menggunakan shuffle_seed untuk mengurangi bias urutan.
    """
    queue: list[dict] = []
    for item in eval_results:
        qid = item["id"]
        golds = gold_by_id.get(qid, [])
        for config_key in ("without_graphrag", "with_graphrag"):
            queue.append(
                {
                    "qid": qid,
                    "config_key": config_key,
                    "question": item["question"],
                    "gold_answers": golds,
                    "model_answer": item[config_key]["answer"],
                }
            )

    rng = random.Random(int(shuffle_seed))
    rng.shuffle(queue)
    for order_idx, task in enumerate(queue, start=1):
        task["eval_order"] = order_idx
        task["blind_id"] = f"cand_{order_idx:02d}"
    return queue


def judge_single_answer(
    client: OpenAI,
    judge_model: str,
    question: str,
    gold_answers: list[str],
    model_answer: str,
    temperature: float | None = None,
    max_tokens: int | None = None,
    seed: int | None = None,
    blind_id: str | None = None,
    eval_order: int | None = None,
) -> tuple[dict, dict]:
    """Nilai 1 jawaban secara buta menggunakan JUDGE_SYSTEM_PROMPT (Lampiran C)."""
    eff_temp = float(JUDGE_CONFIG["temperature"]) if temperature is None else float(temperature)
    eff_max_tokens = int(JUDGE_CONFIG["max_tokens"]) if max_tokens is None else int(max_tokens)
    eff_seed = JUDGE_CONFIG.get("seed") if seed is None else seed

    user_prompt = build_judge_user_prompt(
        question=question,
        gold_answers=gold_answers,
        model_answer=model_answer,
    )
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    kwargs: dict = {
        "model": judge_model,
        "messages": messages,
        "temperature": eff_temp,
        "max_tokens": eff_max_tokens,
    }
    if eff_seed is not None:
        kwargs["seed"] = int(eff_seed)

    resp = client.chat.completions.create(**kwargs)
    raw_content = resp.choices[0].message.content or ""
    verdict, reason = parse_judge_json(raw_content)
    acc = 1 if verdict == "benar" else 0
    em = compute_em(model_answer, gold_answers)

    p_tok, c_tok, src = extract_openai_usage(resp)
    if p_tok is None or c_tok is None:
        p_tok = count_messages_tokens(messages)
        c_tok = count_text_tokens(raw_content)
        src = "tiktoken"

    actual_model = getattr(resp, "model", None) or judge_model
    result = {
        "verdict": verdict,
        "acc": acc,
        "em": em,
        "reason": reason,
        "blind_id": blind_id,
        "eval_order": eval_order,
    }
    call_log = build_call_log_entry(
        qid=blind_id,
        config_name="blind",
        role="judge",
        model=str(actual_model),
        temperature=eff_temp,
        max_tokens=eff_max_tokens,
        seed=eff_seed,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        token_source=src,
        extra={"eval_order": eval_order},
    )
    return result, call_log


def generate_tables(
    eval_results_file: str = EVAL_CONFIG["results_file"],
    judge_results_file: str = EVAL_CONFIG["judge_results_file"],
    output_dir: str = "results",
) -> dict[str, Path]:
    """
    Buat berkas hasil wajib secara deterministik dari eval_results.json & judge_results.json:
      - results/per_question.csv
      - results/table1_metrics.csv & results/table1_metrics.md
      - results/table2_tokens.csv  & results/table2_tokens.md
    """
    eval_path = Path(eval_results_file)
    judge_path = Path(judge_results_file)
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Berkas hasil evaluasi tidak ditemukan: {eval_path}. Jalankan 'python scripts/evaluate.py' terlebih dahulu."
        )
    if not judge_path.exists():
        raise FileNotFoundError(
            f"Berkas hasil judge tidak ditemukan: {judge_path}. Jalankan 'python scripts/judge.py' terlebih dahulu."
        )

    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    judge_data = json.loads(judge_path.read_text(encoding="utf-8"))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_by_id = {item["id"]: item for item in eval_data["results"]}
    judge_items = judge_data["results"]

    # 1. results/per_question.csv (10 baris: 5 pertanyaan x 2 konfigurasi)
    per_q_path = out_dir / "per_question.csv"
    per_q_fields = [
        "id",
        "category",
        "config",
        "question",
        "gold_answers",
        "model_answer",
        "em",
        "verdict",
        "reason",
        "tokens_in",
        "tokens_out",
        "tokens_total",
    ]
    per_q_rows = []
    for j_item in judge_items:
        qid = j_item["id"]
        e_item = eval_by_id[qid]
        gold_str = " || ".join(j_item.get("gold_answers", []))
        for cfg_key, cfg_label in (
            ("without_graphrag", "Tanpa RAG"),
            ("with_graphrag", "GraphRAG"),
        ):
            j_cfg = j_item[cfg_key]
            e_cfg = e_item[cfg_key]
            per_q_rows.append(
                {
                    "id": qid,
                    "category": j_item.get("category", "-"),
                    "config": cfg_label,
                    "question": j_item["question"],
                    "gold_answers": gold_str,
                    "model_answer": j_cfg["answer"],
                    "em": j_cfg["em"],
                    "verdict": j_cfg["verdict"],
                    "reason": j_cfg["reason"],
                    "tokens_in": e_cfg["masuk_token"],
                    "tokens_out": e_cfg["keluar_token"],
                    "tokens_total": e_cfg["total_token"],
                }
            )

    with per_q_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=per_q_fields)
        writer.writeheader()
        writer.writerows(per_q_rows)

    # 2. Tabel 1: Ringkasan metrik EM & Accuracy (judge)
    summary = judge_data["summary"]
    t1_rows = [
        {
            "Konfigurasi": "Tanpa RAG (LLM saja)",
            "EM": f"{summary['without_graphrag']['em_percent']:.2f}% ({summary['without_graphrag'].get('em_count', 0)}/{summary['without_graphrag']['total_questions']})",
            "Accuracy (judge)": f"{summary['without_graphrag']['acc_percent']:.2f}% ({summary['without_graphrag']['benar_count']}/{summary['without_graphrag']['total_questions']})",
        },
        {
            "Konfigurasi": "GraphRAG",
            "EM": f"{summary['with_graphrag']['em_percent']:.2f}% ({summary['with_graphrag'].get('em_count', 0)}/{summary['with_graphrag']['total_questions']})",
            "Accuracy (judge)": f"{summary['with_graphrag']['acc_percent']:.2f}% ({summary['with_graphrag']['benar_count']}/{summary['with_graphrag']['total_questions']})",
        },
    ]

    t1_csv = out_dir / "table1_metrics.csv"
    with t1_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Konfigurasi", "EM", "Accuracy (judge)"])
        writer.writeheader()
        writer.writerows(t1_rows)

    t1_md = out_dir / "table1_metrics.md"
    t1_md_lines = [
        "Tabel 1. Ringkasan metrik pada 5 pertanyaan.",
        "",
        "| Konfigurasi | EM | Accuracy (judge) |",
        "| :--- | :---: | :---: |",
    ]
    for r in t1_rows:
        t1_md_lines.append(f"| {r['Konfigurasi']} | {r['EM']} | {r['Accuracy (judge)']} |")
    t1_md.write_text("\n".join(t1_md_lines) + "\n", encoding="utf-8")

    # 3. Tabel 2: Jumlah token per pertanyaan, tanpa RAG dan dengan RAG (GraphRAG)
    token_tbl = eval_data["tabel_token"]
    t2_fields = [
        "No",
        "Masuk (tanpa)",
        "Keluar (tanpa)",
        "Total (tanpa)",
        "Masuk (dengan)",
        "Keluar (dengan)",
        "Total (dengan)",
        "Selisih (%)",
    ]
    t2_rows = []
    for row in token_tbl["per_pertanyaan"]:
        t2_rows.append(
            {
                "No": row["no"],
                "Masuk (tanpa)": row["masuk_tanpa"],
                "Keluar (tanpa)": row["keluar_tanpa"],
                "Total (tanpa)": row["total_tanpa"],
                "Masuk (dengan)": row["masuk_dengan"],
                "Keluar (dengan)": row["keluar_dengan"],
                "Total (dengan)": row["total_dengan"],
                "Selisih (%)": f"{row['selisih_persen']:+.2f}%",
            }
        )
    avg = token_tbl["rata_rata"]
    t2_rows.append(
        {
            "No": "Rata-rata",
            "Masuk (tanpa)": f"{avg['masuk_tanpa']:.2f}",
            "Keluar (tanpa)": f"{avg['keluar_tanpa']:.2f}",
            "Total (tanpa)": f"{avg['total_tanpa']:.2f}",
            "Masuk (dengan)": f"{avg['masuk_dengan']:.2f}",
            "Keluar (dengan)": f"{avg['keluar_dengan']:.2f}",
            "Total (dengan)": f"{avg['total_dengan']:.2f}",
            "Selisih (%)": f"{avg['selisih_persen']:+.2f}%",
        }
    )

    t2_csv = out_dir / "table2_tokens.csv"
    with t2_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=t2_fields)
        writer.writeheader()
        writer.writerows(t2_rows)

    t2_md = out_dir / "table2_tokens.md"
    t2_md_lines = [
        "Tabel 2. Jumlah token per pertanyaan, tanpa RAG dan dengan RAG (GraphRAG).",
        "",
        "| No | Masuk (tanpa) | Keluar (tanpa) | Total (tanpa) | Masuk (dengan) | Keluar (dengan) | Total (dengan) | Selisih (%) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in t2_rows:
        t2_md_lines.append(
            f"| {r['No']} | {r['Masuk (tanpa)']} | {r['Keluar (tanpa)']} | {r['Total (tanpa)']} "
            f"| {r['Masuk (dengan)']} | {r['Keluar (dengan)']} | {r['Total (dengan)']} | {r['Selisih (%)']} |"
        )
    t2_md.write_text("\n".join(t2_md_lines) + "\n", encoding="utf-8")

    return {
        "per_question_csv": per_q_path,
        "table1_csv": t1_csv,
        "table1_md": t1_md,
        "table2_csv": t2_csv,
        "table2_md": t2_md,
    }


def run_judge(
    questions_file: str = EVAL_CONFIG["questions_file"],
    eval_results_file: str = EVAL_CONFIG["results_file"],
    output_file: str = EVAL_CONFIG["judge_results_file"],
    calls_log_file: str = EVAL_CONFIG["calls_log_file"],
    shuffle_seed: int = int(EVAL_CONFIG.get("shuffle_seed", 42)),
) -> None:
    if not LLM_JUDGE_URL:
        raise RuntimeError("LLM_JUDGE_URL belum diisi di file .env.")

    configured_model = str(JUDGE_CONFIG.get("model", "auto")).strip()
    if not configured_model or configured_model.lower() == "auto":
        judge_model = detect_vllm_model(LLM_JUDGE_URL, OPENAI_API_KEY)
    else:
        judge_model = configured_model

    eff_temp = float(JUDGE_CONFIG["temperature"])
    eff_max_tokens = int(JUDGE_CONFIG["max_tokens"])
    eff_seed = JUDGE_CONFIG.get("seed")

    client = OpenAI(
        base_url=LLM_JUDGE_URL,
        api_key=OPENAI_API_KEY,
        timeout=120,
        default_headers={"ngrok-skip-browser-warning": "true"},
    )

    questions_data = json.loads(Path(questions_file).read_text(encoding="utf-8"))
    gold_by_id = {item["id"]: item.get("gold_answers", []) for item in questions_data}
    eval_data = json.loads(Path(eval_results_file).read_text(encoding="utf-8"))

    # 1. Buat antrean evaluasi BUTA & DIACAK
    queue = build_blind_eval_queue(
        eval_results=eval_data["results"],
        gold_by_id=gold_by_id,
        shuffle_seed=shuffle_seed,
    )

    verdicts_map: dict[tuple[str, str], dict] = {}
    judge_logs: list[dict] = []
    blind_order: list[dict] = []

    for task in queue:
        res, log_entry = judge_single_answer(
            client=client,
            judge_model=judge_model,
            question=task["question"],
            gold_answers=task["gold_answers"],
            model_answer=task["model_answer"],
            temperature=eff_temp,
            max_tokens=eff_max_tokens,
            seed=eff_seed,
            blind_id=task["blind_id"],
            eval_order=task["eval_order"],
        )
        verdicts_map[(task["qid"], task["config_key"])] = res
        judge_logs.append(log_entry)
        blind_order.append(
            {
                "eval_order": task["eval_order"],
                "blind_id": task["blind_id"],
                "qid": task["qid"],
                "config": task["config_key"],
            }
        )
        print(
            f"[Judge {task['eval_order']:02d}/{len(queue)}] {task['blind_id']} "
            f"-> verdict={res['verdict']} (EM={res['em']})"
        )

    append_call_logs(calls_log_file, judge_logs)

    # 2. Pemetaan kembali (unblinding) setelah seluruh penilaian selesai
    judged_items = []
    for idx, item in enumerate(eval_data["results"], start=1):
        qid = item["id"]
        golds = gold_by_id.get(qid, [])
        ev_no = verdicts_map[(qid, "without_graphrag")]
        ev_yes = verdicts_map[(qid, "with_graphrag")]

        judged_items.append(
            {
                "no": idx,
                "id": qid,
                "category": item.get("category", "-"),
                "question": item["question"],
                "gold_answers": golds,
                "without_graphrag": {
                    "answer": item["without_graphrag"]["answer"],
                    **ev_no,
                },
                "with_graphrag": {
                    "answer": item["with_graphrag"]["answer"],
                    **ev_yes,
                },
            }
        )
        print(
            f"[{idx}/{len(eval_data['results'])}] {qid} | "
            f"Tanpa GraphRAG -> ACC:{ev_no['acc']} EM:{ev_no['em']} ({ev_no['verdict']}) | "
            f"Dengan GraphRAG -> ACC:{ev_yes['acc']} EM:{ev_yes['em']} ({ev_yes['verdict']})"
        )

    total = len(judged_items) or 1
    summary = {
        "without_graphrag": {
            "acc_ratio": round(sum(x["without_graphrag"]["acc"] for x in judged_items) / total, 4),
            "acc_percent": round(sum(x["without_graphrag"]["acc"] for x in judged_items) / total * 100, 2),
            "em_ratio": round(sum(x["without_graphrag"]["em"] for x in judged_items) / total, 4),
            "em_percent": round(sum(x["without_graphrag"]["em"] for x in judged_items) / total * 100, 2),
            "benar_count": sum(x["without_graphrag"]["acc"] for x in judged_items),
            "em_count": sum(x["without_graphrag"]["em"] for x in judged_items),
            "total_questions": len(judged_items),
        },
        "with_graphrag": {
            "acc_ratio": round(sum(x["with_graphrag"]["acc"] for x in judged_items) / total, 4),
            "acc_percent": round(sum(x["with_graphrag"]["acc"] for x in judged_items) / total * 100, 2),
            "em_ratio": round(sum(x["with_graphrag"]["em"] for x in judged_items) / total, 4),
            "em_percent": round(sum(x["with_graphrag"]["em"] for x in judged_items) / total * 100, 2),
            "benar_count": sum(x["with_graphrag"]["acc"] for x in judged_items),
            "em_count": sum(x["with_graphrag"]["em"] for x in judged_items),
            "total_questions": len(judged_items),
        },
    }

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "judged_at": datetime.now().isoformat(timespec="seconds"),
        "judge_endpoint": LLM_JUDGE_URL,
        "judge_model": judge_model,
        "evaluated_model": eval_data.get("model", ""),
        "decoding_params": {
            "temperature": eff_temp,
            "max_tokens": eff_max_tokens,
            "seed": eff_seed,
        },
        "blind_evaluation": True,
        "shuffle_seed": int(shuffle_seed),
        "prompt_sha256": prompt_sha256(JUDGE_SYSTEM_PROMPT),
        "blind_order": blind_order,
        "summary": summary,
        "results": judged_items,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Hasil LLM-as-a-Judge tersimpan di: {out_path.resolve()}")

    # 3. Otomatis buat results/per_question.csv, Tabel 1, dan Tabel 2
    paths = generate_tables(
        eval_results_file=eval_results_file,
        judge_results_file=output_file,
    )
    for name, path in paths.items():
        print(f"Tersimpan [{name}]: {path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Penilaian EM & LLM-as-a-Judge (buta & acak) + pembuatan CSV & tabel hasil."
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Hanya membuat ulang results/per_question.csv & Tabel 1-2 tanpa memanggil API judge.",
    )
    args = parser.parse_args()

    if args.tables_only:
        paths = generate_tables()
        for name, path in paths.items():
            print(f"Tersimpan [{name}]: {path.resolve()}")
    else:
        run_judge()


if __name__ == "__main__":
    main()
