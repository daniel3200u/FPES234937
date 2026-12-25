# Hetionet Biomedical Knowledge Graph — Agentic GraphRAG

Sistem tanya-jawab biomedis berbasis **Agentic Multi-Hop GraphRAG** menggunakan **Knowledge Graph Hetionet v1.0** pada **Neo4j AuraDB**, diorkestrasi dengan **LangChain**, model **vLLM (`Qwen/Qwen3-8B-AWQ`)** yang di-*host* pada GPU Kaggle, serta antarmuka web **Streamlit**.

---

## Fitur Utama
- **4 Entitas Biomedis Terkurasi:** `Gene`, `Compound` (obat/senyawa), `Disease` (penyakit), dan `SideEffect` (efek samping).
- **8 Tool Retrieval & Algoritma Graf di Neo4j (`graph.py`):**
  1. `search_hetionet_graph` — Pencarian relasi langsung (*1-hop ego-network*).
  2. `trace_compound_effect` — Profil farmakologi lengkap sebuah obat (`TREATS`, `PALLIATES`, `BINDS`, `RESEMBLES`, `CAUSES`).
  3. `trace_gene_compound_effect` — Penelusuran *metapath* 2–3 hop dari `Gene -> Compound -> Disease & SideEffect`.
  4. `trace_disease_therapy_effect` — Penelusuran *metapath* 2–3 hop dari `Disease -> Gene & Compound -> SideEffect` (`limit=15`).
  5. `find_multihop_connection` — Pencarian jalur terpendek (`allShortestPaths`, 1–3 hop) antar dua entitas.
  6. `get_top_central_entities` — Pemeringkatan *Hub* (**Degree Centrality**) & *Bridge* (**Betweenness Centrality**).
  7. `find_similar_entities` — Kemiripan profil biologis berbasis **Jaccard Node Similarity**.
  8. `get_entity_community` — Eksplorasi klaster ekosistem biologis berbasis **Louvain Community Detection**.
- **Perbandingan Evaluasi Otomatis:** Pengujian berdampingan antara kondisi **Tanpa GraphRAG (Baseline LLM)** vs **Dengan GraphRAG (Neo4j Hetionet)**.

---

## Struktur File
| File | Deskripsi |
| :--- | :--- |
| `Migrate.py` | Migrasi node & relasi terfilter dari `hetionet-v1.0.json.bz2` ke Neo4j AuraDB. |
| `compute_metrics.py` | Pra-komputasi metrik `degree`, `betweenness`, dan `community_id` (Louvain) ke Neo4j. |
| `config.py` | Memuat variabel `.env` dan menyimpan `DEFAULT_SYSTEM_PROMPT`. |
| `graph.py` | Koneksi Neo4j AuraDB, fungsi query Cypher 1–3 hop & algoritma graf, serta `@tool` LangChain. |
| `llm.py` | Inisialisasi `ChatOpenAI` (vLLM Kaggle), pembuatan LangChain Agent, dan *fallback* GraphRAG. |
| `main.py` | Sesi chat CLI interaktif **Dengan GraphRAG**. |
| `app.py` | Antarmuka Web Streamlit (**Chat AI Biomedis** + **Eksplorasi Graph Neo4j Langsung**). |
| `baseline_llm.py` | Sesi chat CLI interaktif *streaming* **Tanpa GraphRAG** (Baseline LLM murni). |
| `evaluate.py` | Skrip evaluasi otomatis untuk membandingkan output & token **Tanpa GraphRAG** vs **Dengan GraphRAG**. |
| `judge.py` | Skrip **LLM-as-a-Judge** untuk menilai **ACC**, **EM**, dan deteksi halusinasi berdasarkan *Ground Truth*. |
| `json_data/eval_questions.json` | Daftar 5 pertanyaan uji evaluasi beserta *Ground Truth* (`gold_answers`). |
| `json_data/eval_results.json` | Hasil output evaluasi model & tabel token (Tanpa vs Dengan GraphRAG). |
| `json_data/judge_results.json` | Hasil penilaian **ACC** & **EM** oleh LLM-as-a-Judge. |

---

## Instalasi & Konfigurasi

1. **Install dependensi Python:**
   ```powershell
   pip install -r requirements.txt
   ```

2. **Atur file `.env`:**
   ```env
   OPENAI_BASE_URL=https://xxxx.ngrok-free.app/v1
   LLM_JUDGE_URL=https://yyyy.ngrok-free.app/v1
   OPENAI_API_KEY=Noblesse12
   LLM_MODEL=Qwen/Qwen3-8B-AWQ

   NEO4J_URI=neo4j+s://700acbec.databases.neo4j.io
   NEO4J_USERNAME=700acbec
   NEO4J_PASSWORD=<password_neo4j_kamu>
   ```

3. **(Opsional, cukup 1x) Hitung metrik Centrality & Louvain ke Neo4j:**
   ```powershell
   python compute_metrics.py
   ```

---

## Cara Menjalankan

### 1. Menjalankan Sistem **Dengan GraphRAG** (Neo4j + LLM)
- **Melalui UI Web Streamlit (Disarankan):**
  ```powershell
  streamlit run app.py
  ```
- **Melalui Terminal CLI:**
  ```powershell
  python main.py
  ```

---

### 2. Menjalankan **LLM Tanpa GraphRAG** (Baseline Murni)
Untuk menguji kemampuan dasar model vLLM (`Qwen/Qwen3-8B-AWQ`) **tanpa** bantuan Knowledge Graph Neo4j, jalankan:

```powershell
python baseline_llm.py
```

Atau dapat dijalankan secara mandiri dengan potongan skrip OpenAI client berikut:

```python
from openai import OpenAI
from config import LLM_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL

client = OpenAI(
    base_url=OPENAI_BASE_URL,
    api_key=OPENAI_API_KEY,
    timeout=120,
)

SYSTEM_PROMPT = (
    "You're a Biomedic Expert who helps analyze biomedical concepts "
    "(Gene, Compound, Disease, SideEffect). "
    "ATURAN OUTPUT KE USER: "
    "Jawab secara akurat berdasarkan pengetahuan biomedis dan jangan mengarang fakta. "
    "Selalu jawab dalam Bahasa Indonesia yang jelas dalam bentuk paragraf. "
    "Jika menyebutkan nama entitas medis, obat generik, penyakit, atau simbol gen "
    "dalam Bahasa Inggris (seperti Acetylsalicylic acid, Acetaminophen, diabetes mellitus, "
    "PTGS2, atau EGFR), tampilkan namanya dengan jelas dan sertakan artinya dalam Bahasa Indonesia."
)

messages = [{"role": "system", "content": SYSTEM_PROMPT}]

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
        messages[:] = [{"role": "system", "content": SYSTEM_PROMPT}]
        print("Riwayat chat direset.\n")
        continue

    messages.append({"role": "user", "content": user_input})

    try:
        stream = client.chat.completions.create(
            model=LLM_MODEL,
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
```

---

### 3. Evaluasi Otomatis & LLM-as-a-Judge (**Tanpa GraphRAG vs Dengan GraphRAG**)
Daftar pertanyaan uji beserta *Ground Truth* disimpan di dalam `json_data/eval_questions.json`:

| ID | Kategori | Pertanyaan Uji |
| :--- | :--- | :--- |
| **Q1** | Fakta satu hop | *apa efek samping obat ibuprofen ?* |
| **Q2** | Fakta satu hop | *penyakit apa yang diobati oleh aspirin ?* |
| **Q3** | Multi-hop 2 hop | *Senyawa obat apa saja yang mengikat gen BRAF, dan penyakit apa saja yang dapat diobati oleh masing-masing senyawa tersebut?* |
| **Q4** | Multi-hop 2 hop (Limit 15) | *Efek samping apa saja yang ditimbulkan oleh obat-obat untuk mengobati hipertensi?* |
| **Q5** | Multi-hop 3+ hop / perbandingan | *Untuk penyakit asma, gen apa saja yang terkait, obat apa yang menargetkan gen tersebut, dan efek samping apa yang ditimbulkannya?* |

1. **Jalankan generasi jawaban & perhitungan token (`json_data/eval_results.json`):**
   ```powershell
   python evaluate.py
   ```
2. **Jalankan penilaian ACC & EM menggunakan LLM-as-a-Judge (`json_data/judge_results.json`):**
   *(Pastikan `LLM_JUDGE_URL` di `.env` sudah diisi)*
   ```powershell
   python judge.py
   ```
