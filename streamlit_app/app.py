"""Notebook Local : RAG, GraphRAG, quiz et notes, 100 % Ollama (CPU par défaut)."""
import hashlib
import json
import os
import random
import re
import unicodedata
from pathlib import Path

import networkx as nx
import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
QUIZ_MODEL = os.getenv("QUIZ_MODEL", LLM_MODEL)
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
NUM_GPU = int(os.getenv("NUM_GPU", "0"))  # 0 = CPU uniquement
DATA = Path("data")
DATA.mkdir(exist_ok=True)
TRIPLETS_FILE = DATA / "triplets.json"
NOTES_FILE = DATA / "notes.json"

st.set_page_config(page_title="Notebook Local", layout="wide", initial_sidebar_state="expanded")

# ---------- Style ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea {
    font-family: 'Inter', 'Segoe UI', Helvetica, Arial, sans-serif;
}
.stAppDeployButton, #MainMenu, footer { display: none !important; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1180px; }
.app-header {
    background: linear-gradient(135deg, #14293F 0%, #1F3A5F 100%);
    border-radius: 12px; padding: 1.5rem 1.8rem; margin-bottom: 1.4rem; color: #FFFFFF;
}
.app-title { font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em; margin: 0; }
.app-sub { font-size: 0.95rem; color: #C9D6E8; margin: 0.25rem 0 0.9rem 0; }
.chip {
    display: inline-block; font-size: 0.72rem; font-weight: 500; letter-spacing: 0.02em;
    padding: 0.22rem 0.65rem; margin: 0 0.4rem 0.2rem 0; border-radius: 999px;
    background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.22); color: #E6EEF9;
}
.section-label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    color: #6B7A90; margin: 1.1rem 0 0.5rem 0;
}
.stat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.5rem; margin-bottom: 0.4rem; }
.stat { background: #F5F6F8; border: 1px solid #E3E7ED; border-radius: 8px; padding: 0.55rem 0.4rem; text-align: center; }
.stat b { display: block; font-size: 1.15rem; color: #14293F; }
.stat span { font-size: 0.68rem; color: #6B7A90; text-transform: uppercase; letter-spacing: 0.05em; }
.doc-item { font-size: 0.82rem; color: #3C4A5D; padding: 0.3rem 0; border-bottom: 1px solid #EDF0F4; word-break: break-word; }
.doc-item small { color: #6B7A90; }
.empty-state {
    border: 1px dashed #C5CEDB; border-radius: 12px; padding: 2.2rem 1.5rem; text-align: center;
    background: #FFFFFF; color: #3C4A5D; margin: 1rem 0 1.4rem 0;
}
.empty-state h4 { margin: 0 0 0.4rem 0; color: #14293F; font-weight: 600; }
.empty-state p { margin: 0; font-size: 0.9rem; color: #6B7A90; }
[data-testid="stChatMessage"] {
    background: #FFFFFF; border: 1px solid #E3E7ED; border-radius: 10px; padding: 0.9rem 1.1rem;
    margin-bottom: 0.7rem; box-shadow: 0 1px 2px rgba(20,41,63,0.04);
}
.stTabs [data-baseweb="tab-list"] { gap: 0.4rem; border-bottom: 1px solid #E3E7ED; }
.stTabs [data-baseweb="tab"] { font-weight: 500; padding: 0.55rem 1rem; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    border-radius: 8px; font-weight: 500; border: 1px solid #C5CEDB;
}
.stButton > button[kind="primary"] { border: none; }
[data-testid="stSidebar"] { border-right: 1px solid #E3E7ED; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------- Modèles à réflexion ----------
THINKING_MODELS = ("qwen3", "deepseek-r1", "magistral")


def is_thinking_model(model: str) -> bool:
    return any(x in model.lower() for x in THINKING_MODELS)


def think_kw(model: str) -> dict:
    """N'envoie l'option de désactivation du raisonnement qu'aux modèles qui la gèrent."""
    return {"reasoning": False} if is_thinking_model(model) else {}


# ---------- Ressources ----------
@st.cache_resource
def get_llm():
    return ChatOllama(model=LLM_MODEL, temperature=0.2, **think_kw(LLM_MODEL), num_gpu=NUM_GPU, num_ctx=4096, keep_alive="30m")


@st.cache_resource
def get_json_llm():
    return ChatOllama(model=LLM_MODEL, temperature=0, format="json", **think_kw(LLM_MODEL), num_gpu=NUM_GPU, num_ctx=2048, keep_alive="30m")


@st.cache_resource
def get_quiz_llm():
    return ChatOllama(
        model=QUIZ_MODEL, temperature=0, format="json", **think_kw(QUIZ_MODEL),
        num_gpu=NUM_GPU, num_ctx=2048, num_predict=1500, keep_alive="30m",
    )


@st.cache_resource
def get_store(nb_id):
    return Chroma(
        collection_name=f"nb_{nb_id}",
        embedding_function=OllamaEmbeddings(model=EMBED_MODEL, num_gpu=NUM_GPU),
        persist_directory=str(DATA / "chroma"),
    )


def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


import shutil
import auth

user = auth.require_login()


def drop_notebook(i):
    get_store(i).delete_collection()
    get_store.clear()
    shutil.rmtree(DATA / f"nb_{i}", ignore_errors=True)


nb_id = auth.notebook_sidebar(user, drop_notebook)
NB_DIR = DATA / f"nb_{nb_id}"
NB_DIR.mkdir(exist_ok=True)
TRIPLETS_FILE = NB_DIR / "triplets.json"
NOTES_FILE = NB_DIR / "notes.json"
llm, json_llm, store = get_llm(), get_json_llm(), get_store(nb_id)

st.session_state.triplets = load_json(TRIPLETS_FILE, [])
st.session_state.notes = load_json(NOTES_FILE, [])
st.session_state.setdefault("messages", [])
st.session_state.setdefault("quiz", None)


# ---------- Utilitaires ----------
FR_WORDS = {"le", "la", "les", "des", "un", "une", "est", "sont", "quel", "quelle", "quels",
            "quelles", "comment", "pourquoi", "que", "qui", "et", "du", "ce", "ces", "dans",
            "pour", "sur", "avec", "quoi", "où", "combien", "donne", "explique", "résume"}
OVERVIEW_RE = re.compile(
    r"(r[ée]sum|de quoi (parle|traite)|ce (document|cours|pdf|texte)|principe|principaux|"
    r"overview|summar|main (idea|point)|what is this|about this)",
    re.IGNORECASE,
)


EN_WORDS = {"the", "what", "how", "is", "are", "of", "to", "in", "why", "which", "who", "does", "do",
            "explain", "summarize", "summary", "give", "list", "this", "that", "with", "for", "about", "describe"}


def detect_lang(text: str) -> str:
    """Français par défaut ; anglais seulement si des mots anglais courants sont détectés."""
    t = text.lower()
    words = set(re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", t))
    if words & FR_WORDS or re.search(r"[àâçéèêëîïôûùüÿœ]", t):
        return "French"
    if words & EN_WORDS:
        return "English"
    return "French"


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def hide_thinking(stream, buffered: bool = True):
    """Masque tout ce qui précède </think>. Sans modèle à réflexion, la réponse est streamée directement."""
    if not buffered:
        yield from stream
        return
    buf, done = "", False
    for chunk in stream:
        if done:
            yield chunk
            continue
        buf += chunk
        if "</think>" in buf:
            done = True
            rest = buf.split("</think>", 1)[1].lstrip()
            if rest:
                yield rest
    if not done:
        yield buf


# ---------- Ingestion ----------
def read_file(file) -> list[Document]:
    """Un Document par page (PDF) ou un seul (TXT/MD), avec métadonnées."""
    name = file.name
    if name.lower().endswith(".pdf"):
        reader = PdfReader(file)
        docs = []
        for i, p in enumerate(reader.pages):
            txt = p.extract_text() or ""
            if txt.strip():
                docs.append(Document(page_content=txt, metadata={"source": name, "page": i + 1}))
        return docs
    text = file.read().decode("utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"source": name, "page": 1})]


def extract_triplets(text: str) -> list[list[str]]:
    prompt = (
        "/no_think\n"
        "Extrais les relations factuelles du texte sous forme de triplets. "
        'Réponds en JSON : {"triplets": [["sujet", "relation", "objet"]]}. '
        "Sujet et objet = entités courtes (personne, organisation, concept, lieu). "
        "Relation = verbe ou groupe verbal court. Maximum 8 triplets. "
        "Écris les triplets dans la langue du texte. Ignore les métadonnées : auteurs, e-mails, "
        "affiliations, dates de publication, numéros de page, remerciements. "
        "Ne garde que les concepts, définitions, méthodes et résultats.\n\n"
        f"Texte :\n{text}"
    )
    try:
        raw = json_llm.invoke(prompt).content
        items = json.loads(strip_think(raw)).get("triplets", [])
        return [[str(x).strip() for x in t] for t in items if isinstance(t, list) and len(t) == 3]
    except Exception:
        return []


def index_document(file, build_graph_flag: bool, max_graph_chunks: int):
    pages = read_file(file)
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    if not chunks:
        return 0, 0
    ids = [hashlib.md5(f"{file.name}-{i}-{c.page_content}".encode()).hexdigest() for i, c in enumerate(chunks)]
    store.add_documents(chunks, ids=ids)

    n_triplets = 0
    if build_graph_flag:
        # évite les doublons si le fichier est réindexé
        st.session_state.triplets = [t for t in st.session_state.triplets if t["source"] != file.name]
        bar = st.progress(0.0, text="Extraction du graphe de connaissances")
        step = max(1, len(chunks) // max_graph_chunks)
        subset = chunks[::step][:max_graph_chunks]  # réparti sur tout le document
        for i, c in enumerate(subset):
            for s, r, o in extract_triplets(c.page_content):
                st.session_state.triplets.append(
                    {"s": s, "r": r, "o": o, "source": c.metadata["source"], "page": c.metadata["page"]}
                )
                n_triplets += 1
            bar.progress((i + 1) / len(subset))
        save_json(TRIPLETS_FILE, st.session_state.triplets)
        bar.empty()
    return len(chunks), n_triplets


def norm(x) -> str:
    x = unicodedata.normalize("NFKD", str(x).lower())
    x = "".join(c for c in x if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", x))


def build_graph(triplets) -> nx.MultiDiGraph:
    """Fusionne les variantes (casse, accents) et ignore les nœuds numériques."""
    g, names = nx.MultiDiGraph(), {}
    for t in triplets:
        a, b = norm(t["s"]), norm(t["o"])
        if len(a) < 2 or len(b) < 2 or a.isdigit() or b.isdigit():
            continue
        g.add_edge(names.setdefault(a, t["s"]), names.setdefault(b, t["o"]),
                   relation=t["r"], source=t["source"], page=t["page"])
    return g


def corpus_stats():
    """Retourne ({document: nombre de segments}, total de segments)."""
    try:
        data = store.get(include=["metadatas"])
        counts = {}
        for m in data["metadatas"]:
            if m:
                counts[m["source"]] = counts.get(m["source"], 0) + 1
        return counts, len(data["ids"])
    except Exception:
        return {}, 0


# ---------- Retrieval ----------
def overview_docs(flt, k: int) -> list[Document]:
    """Échantillon réparti sur tout le document, pour les questions générales (résumé, principe...)."""
    data = store.get(where=flt, include=["documents", "metadatas"]) if flt else store.get(include=["documents", "metadatas"])
    items = sorted(zip(data["documents"], data["metadatas"]), key=lambda x: (x[1]["source"], x[1]["page"]))
    n = len(items)
    if n == 0:
        return []
    m = min(k, n)
    idx = sorted({min(n - 1, int((i + 0.5) * n / m)) for i in range(m)})  # évite première et dernière page
    return [Document(page_content=items[i][0], metadata=items[i][1]) for i in idx]


def retrieve(question: str, flt, k: int) -> list[Document]:
    if OVERVIEW_RE.search(question):
        return overview_docs(flt, k + 1)
    return store.similarity_search(question, k=k, filter=flt)


def graph_context(question: str, g: nx.MultiDiGraph, limit: int = 12) -> str:
    q = f" {norm(question)} "
    words = {w for w in q.split() if len(w) > 4}
    found = [n for n in g.nodes if f" {norm(n)} " in q or words & set(norm(n).split())]
    if not found and OVERVIEW_RE.search(question):
        found = sorted(g.nodes, key=g.degree, reverse=True)[:5]
    lines = []
    for n in found:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            line = f"{u} --{d['relation']}--> {v} ({d['source']}, p.{d['page']})"
            if line not in lines:
                lines.append(line)
    return "\n".join(lines[:limit])


def answer_stream(question: str, flt, k: int, triplets):
    lang = detect_lang(question)
    docs = retrieve(question, flt, k)
    sources_txt = "\n\n".join(
        f"[{i + 1}] ({d.metadata['source']}, p.{d.metadata['page']})\n{d.page_content}" for i, d in enumerate(docs)
    )
    g_ctx = graph_context(question, build_graph(triplets))
    system = (
        "/no_think\n"
        f"You are a research assistant. ALWAYS answer in {lang}, the language of the user's question, "
        "even if the sources are in another language. Never show your reasoning. "
        "Answer only from the SOURCES and the GRAPH below. Cite sources with [1], [2]... "
        "If the question is general (summary, main idea), summarize the main ideas found in the SOURCES. "
        "If the information is missing, say so.\n\n"
        f"SOURCES:\n{sources_txt}\n\nKNOWLEDGE GRAPH:\n{g_ctx or '(no relevant relation)'}"
    )
    history = []
    for m in st.session_state.messages[-6:]:
        history.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
    msgs = [SystemMessage(system), *history, HumanMessage(question)]
    return hide_thinking((c.content for c in llm.stream(msgs)), is_thinking_model(LLM_MODEL)), docs, g_ctx


import rag

retrieve = rag.enhance(retrieve, store, llm, lambda: active_triplets, norm)


# ---------- Quiz ----------
def generate_quiz(n: int, topic: str, flt):
    docs = store.similarity_search(topic, k=3, filter=flt) if topic else overview_docs(flt, 3)
    if not docs:
        return None
    ctx = "\n\n".join(d.page_content for d in docs)[:2500]
    lang = "français" if detect_lang(topic or "le") == "French" else "English"
    prompt = (
        f"/no_think\nCrée {n} questions à choix multiples en {lang}, basées uniquement sur ce contenu. "
        "Formule des questions nouvelles, sans numéro, avec exactement 4 options. "
        "Chaque question doit être différente et porter sur un concept du contenu, "
        "pas sur le titre, les auteurs ou la structure du document. "
        'JSON strict : {"questions": [{"question": "...", "options": ["...","...","...","..."], '
        '"answer": "<copie exacte de la bonne option>"}]}\n\n'
        f"Contenu :\n{ctx}"
    )
    for _ in range(2):  # une seconde tentative si le JSON est invalide
        try:
            data = get_quiz_llm().invoke(prompt).content
            qs = json.loads(strip_think(data)).get("questions", [])
            qs = [q for q in qs if q.get("answer") in q.get("options", []) and len(q["options"]) >= 4]
            uniq, seen = [], set()
            for q in qs:  # supprime les questions en double
                key = re.sub(r"\W+", " ", q["question"].lower()).strip()
                if key not in seen:
                    seen.add(key)
                    uniq.append(q)
            qs = uniq
            for q in qs:
                q["question"] = re.sub(r"^\s*\d+\s*[\.\)\-:]\s*", "", q["question"]).strip()
                random.shuffle(q["options"])
            if qs:
                return qs
        except Exception:
            continue
    return None


# ---------- Graphe : visualisation ----------
def graph_dot(triplets, query: str = "", max_edges: int = 40) -> str:
    def esc(x):
        return str(x).replace('"', "'").replace("\\", "")[:42]

    seen, rows = set(), []
    for t in triplets:
        key = (t["s"].lower(), t["r"].lower(), t["o"].lower())
        if key in seen:
            continue
        seen.add(key)
        rows.append(t)
    if query:
        rows = [t for t in rows if query.lower() in f"{t['s']} {t['r']} {t['o']}".lower()]
    else:
        deg = {}
        for t in rows:
            deg[t["s"]] = deg.get(t["s"], 0) + 1
            deg[t["o"]] = deg.get(t["o"], 0) + 1
        rows.sort(key=lambda t: deg[t["s"]] + deg[t["o"]], reverse=True)
    rows = rows[:max_edges]
    edges = "".join(f'"{esc(t["s"])}" -> "{esc(t["o"])}" [label="{esc(t["r"])}"]; ' for t in rows)
    return (
        'digraph G { rankdir=LR; bgcolor="transparent"; '
        'node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#1F3A5F", '
        'fontname="Helvetica", fontsize=11]; '
        'edge [color="#6B7A90", fontname="Helvetica", fontsize=9, fontcolor="#3C4A5D"]; '
        + edges + "}"
    )


def to_markdown() -> str:
    out = ["# Notes Notebook Local\n"]
    for n in st.session_state.notes:
        out.append(f"## {n['title']}\n\n{n['content']}\n")
    return "\n".join(out)


# ---------- En-tête ----------
mode = "CPU" if NUM_GPU == 0 else "GPU"
st.markdown(
    f"""
<div class="app-header">
  <p class="app-title">Notebook Local</p>
  <p class="app-sub">Assistant documentaire RAG et GraphRAG, exécuté entièrement sur votre machine.</p>
  <span class="chip">Conversation : {LLM_MODEL}</span>
  <span class="chip">Quiz : {QUIZ_MODEL}</span>
  <span class="chip">Embeddings : {EMBED_MODEL}</span>
  <span class="chip">Calcul : {mode}</span>
  <span class="chip">Documents et modèles 100 % locaux</span>
</div>
""",
    unsafe_allow_html=True,
)

# ---------- Barre latérale ----------
with st.sidebar:
    st.markdown('<div class="section-label">Importer des documents</div>', unsafe_allow_html=True)
    files = st.file_uploader("PDF, TXT ou MD", type=["pdf", "txt", "md"], accept_multiple_files=True, label_visibility="collapsed", key=f"up_{nb_id}")
    st.markdown('<div class="section-label">Options</div>', unsafe_allow_html=True)
    use_graph = st.checkbox("Construire le graphe de connaissances", value=True)
    max_chunks = st.slider("Segments analysés pour le graphe", 5, 60, 20, help="L'extraction est lente sur CPU.")
    top_k = st.slider("Passages utilisés par réponse", 3, 8, 5, help="Plus de passages = réponse mieux documentée mais plus lente.")
    if st.button("Indexer les documents", type="primary", disabled=not files, width="stretch"):
        for f in files:
            with st.spinner(f"Indexation de {f.name}"):
                nc, nt = index_document(f, use_graph, max_chunks)
            st.success(f"{f.name} : {nc} segments, {nt} relations")

    counts, n_chunks = corpus_stats()
    n_rel = len(st.session_state.triplets)
    st.markdown('<div class="section-label">Corpus</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="stat-grid"><div class="stat"><b>{len(counts)}</b><span>Documents</span></div>'
        f'<div class="stat"><b>{n_chunks}</b><span>Segments</span></div>'
        f'<div class="stat"><b>{n_rel}</b><span>Relations</span></div></div>',
        unsafe_allow_html=True,
    )
    for name, c in counts.items():
        st.markdown(f'<div class="doc-item">{name}<br><small>{c} segments</small></div>', unsafe_allow_html=True)

    options = list(counts)
    st.markdown('<div class="section-label">Documents actifs</div>', unsafe_allow_html=True)
    active = st.multiselect(
        "Documents utilisés pour les réponses, le quiz et le graphe", options, default=options,
        help="Seuls ces documents sont interrogés.",
    )
    flt = {"source": {"$in": active}} if active else None
    active_triplets = [t for t in st.session_state.triplets if t["source"] in active]

    st.markdown('<div class="section-label">Maintenance</div>', unsafe_allow_html=True)
    if st.button("Réinitialiser le corpus", width="stretch"):
        store.delete_collection()
        get_store.clear()
        TRIPLETS_FILE.unlink(missing_ok=True)
        st.session_state.triplets, st.session_state.messages, st.session_state.quiz = [], [], None
        auth.save_chat(nb_id)
        st.rerun()

# ---------- Onglets ----------
tab_chat, tab_quiz, tab_graph, tab_notes, tab_map = st.tabs(["Conversation", "Quiz", "Graphe de connaissances", "Notes et exports", "Carte mentale"])

with tab_chat:
    history_box = st.container()
    question = st.chat_input("Posez votre question...")

    with history_box:
        if not st.session_state.messages and not question:
            st.markdown(
                '<div class="empty-state"><h4>Posez une question sur vos documents</h4>'
                "<p>Importez un document dans la barre latérale, lancez l'indexation, puis interrogez-le. "
                "Chaque réponse cite le fichier et la page source. Utilisez « Documents actifs » pour "
                "choisir le document interrogé.</p></div>",
                unsafe_allow_html=True,
            )
        for i, m in enumerate(st.session_state.messages):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("sources"):
                    with st.expander("Références"):
                        for s in m["sources"]:
                            st.caption(s)
                if m["role"] == "assistant" and st.button("Enregistrer comme note", key=f"save_{i}"):
                    q = st.session_state.messages[i - 1]["content"]
                    st.session_state.notes.append({"title": q[:60], "content": m["content"]})
                    save_json(NOTES_FILE, st.session_state.notes)
                    st.toast("Note enregistrée")

        if question:
            with st.chat_message("user"):
                st.markdown(question)
            if n_chunks == 0:
                st.warning("Indexez d'abord au moins un document.")
            elif not active:
                st.warning("Sélectionnez au moins un document actif dans la barre latérale.")
            else:
                with st.chat_message("assistant"):
                    with st.spinner("Recherche dans le corpus"):
                        stream, docs, g_ctx = answer_stream(question, flt, top_k, active_triplets)
                        full = st.write_stream(stream)
                    srcs = [
                        f"[{i + 1}] {d.metadata['source']}, page {d.metadata['page']} : {d.page_content[:200]}..."
                        for i, d in enumerate(docs)
                    ]
                    if g_ctx:
                        srcs.append("Relations du graphe :\n" + g_ctx)
                    with st.expander("Références"):
                        for s in srcs:
                            st.caption(s)
                st.session_state.messages += [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": full, "sources": srcs},
                ]
                auth.save_chat(nb_id)
                st.rerun()

with tab_quiz:
    st.markdown('<div class="section-label">Paramètres du quiz</div>', unsafe_allow_html=True)
    st.caption("Le quiz porte sur les documents actifs sélectionnés dans la barre latérale.")
    c1, c2 = st.columns(2)
    n_q = c1.slider("Nombre de questions", 3, 10, 4)
    topic = c2.text_input("Thème (optionnel)", placeholder="Exemple : mécanisme d'attention")
    if st.button("Générer le quiz", type="primary"):
        if not active:
            st.warning("Sélectionnez au moins un document actif.")
        else:
            with st.spinner("Génération du quiz"):
                st.session_state.quiz = generate_quiz(n_q, topic, flt)
            if not st.session_state.quiz:
                st.error("Échec de la génération avec le modèle de quiz actuel (JSON invalide). Réessayez, ou relancez l'application avec un modèle plus grand pour le quiz.")
    quiz = st.session_state.quiz
    if quiz:
        st.markdown('<div class="section-label">Questions</div>', unsafe_allow_html=True)
        with st.form("quiz_form"):
            answers = [
                st.radio(f"{i + 1}. {q['question']}", q["options"], index=None, key=f"qz{i}")
                for i, q in enumerate(quiz)
            ]
            submitted = st.form_submit_button("Corriger")
        if submitted:
            score = sum(a == q["answer"] for a, q in zip(answers, quiz))
            st.subheader(f"Score : {score} / {len(quiz)}")
            for q, a in zip(quiz, answers):
                (st.success if a == q["answer"] else st.error)(
                    f"{q['question']}\n\nBonne réponse : **{q['answer']}**"
                )
        quiz_md = "\n\n".join(
            f"**{i + 1}. {q['question']}**\n"
            + "\n".join(f"- {o}" for o in q["options"])
            + f"\n\nRéponse : {q['answer']}"
            for i, q in enumerate(quiz)
        )
        st.download_button("Télécharger le quiz (Markdown)", quiz_md, "quiz.md", "text/markdown")

with tab_graph:
    g = build_graph(active_triplets)
    m1, m2, m3 = st.columns(3)
    m1.metric("Entités", g.number_of_nodes())
    m2.metric("Relations", g.number_of_edges())
    m3.metric("Composantes connexes", nx.number_weakly_connected_components(g) if g.number_of_nodes() else 0)
    if g.number_of_edges():
        query = st.text_input("Filtrer par entité ou relation", placeholder="Exemple : attention")
        st.markdown('<div class="section-label">Visualisation</div>', unsafe_allow_html=True)
        st.caption("Les 40 relations les plus connectées, ou celles correspondant au filtre.")
        st.graphviz_chart(graph_dot(active_triplets, query))
        st.markdown('<div class="section-label">Table des relations</div>', unsafe_allow_html=True)
        rows = [
            {"Sujet": t["s"], "Relation": t["r"], "Objet": t["o"], "Source": f"{t['source']}, p. {t['page']}"}
            for t in active_triplets
            if not query or query.lower() in f"{t['s']} {t['r']} {t['o']}".lower()
        ]
        st.dataframe(rows, width="stretch")
        st.download_button(
            "Exporter le graphe (JSON)",
            json.dumps(active_triplets, ensure_ascii=False, indent=2),
            "graph.json",
            "application/json",
        )
    else:
        st.info("Aucun graphe pour les documents actifs. Cochez « Construire le graphe » avant d'indexer.")

with tab_notes:
    if not st.session_state.notes:
        st.info("Utilisez « Enregistrer comme note » sous une réponse de la conversation.")
    for i, n in enumerate(st.session_state.notes):
        with st.expander(n["title"]):
            st.markdown(n["content"])
            if st.button("Supprimer cette note", key=f"del{i}"):
                st.session_state.notes.pop(i)
                save_json(NOTES_FILE, st.session_state.notes)
                st.rerun()
    if st.session_state.notes:
        st.download_button("Télécharger toutes les notes (Markdown)", to_markdown(), "notes.md", "text/markdown")


import mindmap


def ask_branch(question):
    stream, docs, _ = answer_stream(question, flt, top_k, active_triplets)
    full = st.write_stream(stream)
    srcs = [f"[{i + 1}] {d.metadata['source']}, page {d.metadata['page']}" for i, d in enumerate(docs)]
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": full, "sources": srcs},
    ]
    auth.save_chat(nb_id)
    st.caption("Réponse ajoutée à la conversation. " + " ; ".join(srcs))


with tab_map:
    mindmap.render(NB_DIR, active, lambda: rag.outline(store, flt), get_quiz_llm, ask_branch)
