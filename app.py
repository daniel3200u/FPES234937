import asyncio
from concurrent.futures import ThreadPoolExecutor
import streamlit as st

from configs.config import (
    DEFAULT_SYSTEM_PROMPT,
    LLM_MODEL,
    NEO4J_URI,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
)
from src.graph import (
    find_louvain_community_members,
    find_path_between_entities,
    find_similar_nodes,
    find_top_central_nodes,
    retrieve_from_graph,
    trace_disease_pathway,
    trace_gene_pathway,
)
from src.llm import build_agent, run_chat_turn


def run_async(coro):
    """Jalankan coroutine dengan aman di dalam runtime Streamlit."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


st.set_page_config(
    page_title="Hetionet Biomedical Knowledge Graph AI",
    page_icon="🧬",
    layout="wide",
)

# Inisialisasi Session State
if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = []
if "lc_history" not in st.session_state:
    st.session_state.lc_history = []
if "tools_supported" not in st.session_state:
    st.session_state.tools_supported = True
if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None

# ================= SIDEBAR =================
with st.sidebar:
    st.title("🧬 Konfigurasi Sistem")
    st.caption("vLLM (Kaggle) + Neo4j AuraDB (Hetionet)")

    base_url_input = st.text_input(
        "vLLM Base URL (Kaggle Tunnel)",
        value=OPENAI_BASE_URL or "",
        placeholder="https://xxxx.ngrok-free.app/v1",
    )
    api_key_input = st.text_input(
        "vLLM API Key",
        value=OPENAI_API_KEY or "EMPTY",
        type="password",
    )
    model_input = st.text_input(
        "Model ID ('auto' = deteksi otomatis)",
        value=LLM_MODEL or "auto",
    )
    temperature_input = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
    )

    st.caption(f"Neo4j Target: `{NEO4J_URI or '(belum diset di .env)'}`")

    if st.button("🗑️ Reset Riwayat Chat", use_container_width=True):
        st.session_state.ui_messages = []
        st.session_state.lc_history = []
        st.session_state.tools_supported = True
        st.rerun()

    st.divider()
    st.subheader("💡 Contoh Pertanyaan")
    sample_questions = [
        "Lacak gen PTGS2: compound apa saja yang mengikatnya, penyakit apa yang diobati, dan efek samping apa yang muncul?",
        "Cari 10 obat yang profil biologisnya paling mirip dengan Ibuprofen menggunakan Jaccard Similarity!",
        "Tampilkan 10 Gene dengan Degree Centrality tertinggi di graf Hetionet!",
        "Apa saja anggota utama dalam komunitas Louvain yang sama dengan penyakit asma?",
        "Bagaimana jalur hubungan antara gen EGFR dengan efek samping demam?",
    ]
    for idx, q in enumerate(sample_questions):
        if st.button(q, key=f"sample_{idx}", use_container_width=True):
            st.session_state.queued_prompt = q
            st.rerun()


@st.cache_resource(show_spinner="Menghubungkan ke server vLLM Kaggle...")
def get_cached_agent(base_url: str, api_key: str, model: str, temperature: float):
    return run_async(
        build_agent(
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            model=model,
            temperature=temperature,
            base_url=base_url,
            api_key=api_key,
        )
    )


# ================= HALAMAN UTAMA =================
st.title("🧬 Hetionet Biomedical Knowledge Graph Assistant")
st.markdown(
    "Analisis relasi **1-hop hingga 3-hop** pada graf **Gene, Compound, Disease, dan SideEffect** "
    "menggunakan **Neo4j AuraDB** & **LangChain (vLLM)**."
)

tab_chat, tab_explorer = st.tabs(["💬 Chat AI Biomedis", "🕸️ Eksplorasi Graph Neo4j Langsung"])

# ----------------- TAB 1: CHAT AI -----------------
with tab_chat:
    for msg in st.session_state.ui_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for tr in msg.get("traces", []):
                with st.expander(f"🔍 Bukti Query Neo4j — `{tr['tool']}`"):
                    if tr.get("args"):
                        st.caption(f"Parameter: `{tr['args']}`")
                    st.code(tr["output"], language="text")

    typed_prompt = st.chat_input("Tanyakan hubungan gen, obat, penyakit, atau efek samping...")
    active_prompt = st.session_state.queued_prompt or typed_prompt
    if st.session_state.queued_prompt:
        st.session_state.queued_prompt = None

    if active_prompt:
        st.session_state.ui_messages.append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            try:
                llm, agent = get_cached_agent(
                    base_url=base_url_input,
                    api_key=api_key_input,
                    model=model_input,
                    temperature=temperature_input,
                )
                with st.spinner(f"Menganalisis graph Neo4j dengan `{llm.model_name}`..."):
                    new_history, answer, traces, supported = run_async(
                        run_chat_turn(
                            llm=llm,
                            agent=agent,
                            user_input=active_prompt,
                            history=st.session_state.lc_history,
                            tools_supported=st.session_state.tools_supported,
                            system_prompt=DEFAULT_SYSTEM_PROMPT,
                        )
                    )
                    st.session_state.lc_history = new_history
                    st.session_state.tools_supported = supported

                st.markdown(answer)
                for tr in traces:
                    with st.expander(f"🔍 Bukti Query Neo4j — `{tr['tool']}`"):
                        if tr.get("args"):
                            st.caption(f"Parameter: `{tr['args']}`")
                        st.code(tr["output"], language="text")

                st.session_state.ui_messages.append(
                    {"role": "assistant", "content": answer, "traces": traces}
                )
            except Exception as err:
                st.error(f"Gagal memproses permintaan: {err}")

# ----------------- TAB 2: GRAPH EXPLORER -----------------
with tab_explorer:
    st.subheader("Uji Langsung Traversal & Algoritma Graf Neo4j (Tanpa LLM)")
    mode = st.selectbox(
        "Pilih Mode Analisis Graph:",
        [
            "1. Rantai 2–3 Hop dari Gene (Gene -> Compound -> Disease & SideEffect)",
            "2. Rantai 2–3 Hop dari Disease (Disease -> Gene & Compound -> SideEffect)",
            "3. Pencari Jalur Multi-Hop antara 2 Entitas",
            "4. Centrality — Top Entitas Hub (Degree) & Bridge (Betweenness)",
            "5. Node Similarity — Kemiripan Profil Biologis (Jaccard)",
            "6. Louvain Community — Klaster Ekosistem Medis",
            "7. Pencarian Tetangga Langsung (1-Hop)",
        ],
    )

    if mode.startswith("1."):
        col1, col2 = st.columns([3, 1])
        gene_in = col1.text_input("Simbol Gene (HGNC)", value="PTGS2")
        lim_in = col2.number_input("Maks Compound", min_value=1, max_value=30, value=8)
        if st.button("Telusuri Rantai Gene", type="primary"):
            with st.spinner("Query ke Neo4j AuraDB..."):
                try:
                    st.code(trace_gene_pathway(gene=gene_in, limit=int(lim_in)), language="text")
                except Exception as err:
                    st.error(str(err))

    elif mode.startswith("2."):
        col1, col2 = st.columns([3, 1])
        dis_in = col1.text_input("Nama Disease (Bahasa Inggris)", value="asthma")
        lim_in = col2.number_input("Maks Compound", min_value=1, max_value=30, value=8)
        if st.button("Telusuri Rantai Disease", type="primary"):
            with st.spinner("Query ke Neo4j AuraDB..."):
                try:
                    st.code(trace_disease_pathway(disease=dis_in, limit=int(lim_in)), language="text")
                except Exception as err:
                    st.error(str(err))

    elif mode.startswith("3."):
        col1, col2, col3 = st.columns([2, 2, 1])
        ent_a = col1.text_input("Entitas A (Inggris)", value="EGFR")
        ent_b = col2.text_input("Entitas B (Inggris)", value="Fever")
        hops_in = col3.number_input("Maks Hop", min_value=1, max_value=3, value=3)
        if st.button("Cari Jalur Multi-Hop", type="primary"):
            with st.spinner("Mencari shortestPath di Neo4j AuraDB..."):
                try:
                    st.code(
                        find_path_between_entities(
                            entity_a=ent_a,
                            entity_b=ent_b,
                            max_hops=int(hops_in),
                        ),
                        language="text",
                    )
                except Exception as err:
                    st.error(str(err))

    elif mode.startswith("4."):
        col1, col2, col3 = st.columns([2, 2, 1])
        lbl_in = col1.selectbox("Tipe Entitas", ["Gene", "Compound", "Disease", "SideEffect"])
        met_in = col2.selectbox(
            "Algoritma Centrality",
            ["degree (Hub / Koneksi Terbanyak)", "betweenness (Bridge / Jembatan)"],
        )
        lim_in = col3.number_input("Top N", min_value=1, max_value=50, value=10)
        if st.button("Hitung Centrality", type="primary"):
            with st.spinner("Mengambil ranking Centrality dari Neo4j..."):
                try:
                    metric_key = "betweenness" if met_in.startswith("betweenness") else "degree"
                    st.code(
                        find_top_central_nodes(label=lbl_in, metric=metric_key, limit=int(lim_in)),
                        language="text",
                    )
                except Exception as err:
                    st.error(str(err))

    elif mode.startswith("5."):
        col1, col2 = st.columns([3, 1])
        sim_ent = col1.text_input("Nama Entitas Acuan (Inggris)", value="Ibuprofen")
        lim_in = col2.number_input("Top N Mirip", min_value=1, max_value=30, value=10)
        if st.button("Cari Entitas Paling Mirip (Jaccard)", type="primary"):
            with st.spinner("Menghitung Jaccard Similarity di Neo4j..."):
                try:
                    st.code(find_similar_nodes(entity=sim_ent, limit=int(lim_in)), language="text")
                except Exception as err:
                    st.error(str(err))

    elif mode.startswith("6."):
        col1, col2 = st.columns([3, 1])
        comm_ent = col1.text_input("Nama Entitas (Inggris)", value="asthma")
        lim_in = col2.number_input("Maks Anggota", min_value=1, max_value=50, value=15)
        if st.button("Lihat Anggota Komunitas Louvain", type="primary"):
            with st.spinner("Mengambil klaster Louvain dari Neo4j..."):
                try:
                    st.code(
                        find_louvain_community_members(entity=comm_ent, limit=int(lim_in)),
                        language="text",
                    )
                except Exception as err:
                    st.error(str(err))

    else:
        col1, col2, col3 = st.columns([2, 1, 1])
        ent_in = col1.text_input("Nama Entitas (Inggris)", value="Acetylsalicylic acid")
        rel_in = col2.selectbox(
            "Filter Relasi",
            ["(Semua)", "TREATS", "PALLIATES", "CAUSES", "BINDS", "ASSOCIATES", "RESEMBLES"],
        )
        lim_in = col3.number_input("Limit", min_value=1, max_value=100, value=25)
        if st.button("Cari Relasi 1-Hop", type="primary"):
            with st.spinner("Query ke Neo4j AuraDB..."):
                try:
                    rel_val = None if rel_in == "(Semua)" else rel_in
                    st.code(
                        retrieve_from_graph(entity=ent_in, rel_type=rel_val, limit=int(lim_in)),
                        language="text",
                    )
                except Exception as err:
                    st.error(str(err))
