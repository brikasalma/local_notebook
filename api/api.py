"""Notebook Local : API FastAPI (Swagger sur /docs) avec RAG, GraphRAG, LangChain, Ollama, ChromaDB, NetworkX."""
import hashlib, hmac, json, os, random, re, secrets, shutil, sqlite3, unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
NUM_GPU = int(os.getenv("NUM_GPU", "0"))  # 0 = CPU
DATA = Path(os.getenv("DATA_DIR", "data")); DATA.mkdir(exist_ok=True)
app = FastAPI(title="Notebook Local API", description="RAG et GraphRAG 100 % local")


def q(sql, args=()):
    con = sqlite3.connect(DATA / "api.db")
    try:
        with con:
            return con.execute(sql, args).fetchall()
    finally:
        con.close()


for ddl in ("CREATE TABLE IF NOT EXISTS users(name TEXT PRIMARY KEY, salt BLOB, hash BLOB)",
            "CREATE TABLE IF NOT EXISTS tokens(t TEXT PRIMARY KEY, name TEXT)",
            "CREATE TABLE IF NOT EXISTS nb(id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT, title TEXT, chat TEXT DEFAULT '[]')"):
    q(ddl)


# ---------- Authentification ----------
class Cred(BaseModel):
    name: str
    password: str


def _hash(pw, salt):
    return hashlib.scrypt(pw.encode(), salt=salt, n=2**14, r=8, p=1)


def _token(name):
    t = secrets.token_urlsafe(32)
    q("INSERT INTO tokens VALUES (?, ?)", (t, name))
    return {"token": t}


@app.post("/register", tags=["auth"])
def register(c: Cred):
    name = c.name.strip().lower()
    if not name or len(c.password) < 8:
        raise HTTPException(400, "Nom requis, mot de passe de 8 caractères minimum")
    if q("SELECT 1 FROM users WHERE name=?", (name,)):
        raise HTTPException(409, "Nom déjà utilisé")
    salt = os.urandom(16)
    q("INSERT INTO users VALUES (?,?,?)", (name, salt, _hash(c.password, salt)))
    return _token(name)


@app.post("/login", tags=["auth"])
def login(c: Cred):
    name = c.name.strip().lower()
    r = q("SELECT salt, hash FROM users WHERE name=?", (name,))
    if not r or not hmac.compare_digest(r[0][1], _hash(c.password, r[0][0])):
        raise HTTPException(401, "Identifiants incorrects")
    return _token(name)


def user(authorization: str = Header("")):
    r = q("SELECT name FROM tokens WHERE t=?", (authorization.removeprefix("Bearer "),))
    if not r:
        raise HTTPException(401, "Non connecté")
    return r[0][0]


def mine(nb: int, u: str = Depends(user)):
    if not q("SELECT 1 FROM nb WHERE id=? AND owner=?", (nb, u)):
        raise HTTPException(404, "Carnet introuvable")
    return nb


# ---------- Modèles et stockage ----------
@lru_cache
def llm(json_mode=False):
    from langchain_ollama import ChatOllama
    return ChatOllama(model=LLM_MODEL, temperature=0 if json_mode else 0.2, format="json" if json_mode else None,
                      num_gpu=NUM_GPU, num_ctx=4096, keep_alive="30m")


@lru_cache
def store(nb):
    from langchain_chroma import Chroma
    from langchain_ollama import OllamaEmbeddings
    return Chroma(collection_name=f"nb_{nb}", persist_directory=str(DATA / "chroma"),
                  embedding_function=OllamaEmbeddings(model=EMBED_MODEL, num_gpu=NUM_GPU))


def tfile(nb):
    return DATA / f"nb_{nb}" / "triplets.json"


def triplets(nb):
    try:
        return json.loads(tfile(nb).read_text(encoding="utf-8"))
    except Exception:
        return []


def norm(x):
    x = "".join(c for c in unicodedata.normalize("NFKD", str(x).lower()) if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", x))


def graph(trs):
    import networkx as nx
    g, names = nx.MultiDiGraph(), {}
    for t in trs:
        a, b = norm(t["s"]), norm(t["o"])
        if len(a) > 1 and len(b) > 1 and not a.isdigit() and not b.isdigit():
            g.add_edge(names.setdefault(a, t["s"]), names.setdefault(b, t["o"]), r=t["r"], source=t["source"], page=t["page"])
    return g


# ---------- Carnets ----------
class Title(BaseModel):
    title: str = "Nouveau carnet"


@app.get("/notebooks", tags=["carnets"])
def notebooks(u: str = Depends(user)):
    return [{"id": i, "title": t} for i, t in q("SELECT id, title FROM nb WHERE owner=? ORDER BY id DESC", (u,))]


@app.post("/notebooks", tags=["carnets"])
def new_notebook(b: Title, u: str = Depends(user)):
    return {"id": q("INSERT INTO nb(owner,title) VALUES (?,?) RETURNING id", (u, b.title.strip() or "Nouveau carnet"))[0][0]}


@app.delete("/notebooks/{nb}", tags=["carnets"])
def del_notebook(nb: int = Depends(mine)):
    try:
        store(nb).delete_collection()
    except Exception:
        pass
    store.cache_clear()
    shutil.rmtree(DATA / f"nb_{nb}", ignore_errors=True)
    q("DELETE FROM nb WHERE id=?", (nb,))
    return {"ok": True}


@app.get("/notebooks/{nb}/chat", tags=["carnets"])
def history(nb: int = Depends(mine)):
    return json.loads(q("SELECT chat FROM nb WHERE id=?", (nb,))[0][0])


# ---------- Indexation ----------
def extract(nb, texts):
    out = triplets(nb)
    for text, src, page in texts:
        prompt = ('Extrais des triplets (sujet, relation, objet) du texte, en JSON : {"triplets": [["s","r","o"]]}. '
                  "Entités courtes, relation = verbe court, 8 maximum, langue du texte. Ignore auteurs, e-mails, remerciements.\n\n" + text)
        try:
            for s, r, o in json.loads(llm(True).invoke(prompt).content).get("triplets", []):
                out.append({"s": str(s), "r": str(r), "o": str(o), "source": src, "page": page})
        except Exception:
            continue
    tfile(nb).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


@app.post("/notebooks/{nb}/documents", tags=["documents"])
def upload(bg: BackgroundTasks, file: UploadFile = File(...), graph_chunks: int = 20, nb: int = Depends(mine)):
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    name = file.filename
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        pages = [Document(page_content=t, metadata={"source": name, "page": i + 1})
                 for i, p in enumerate(PdfReader(file.file).pages) if (t := p.extract_text() or "").strip()]
    else:
        pages = [Document(page_content=file.file.read().decode("utf-8", "ignore"), metadata={"source": name, "page": 1})]
    chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(pages)
    if not chunks:
        raise HTTPException(422, "Aucun texte lisible (PDF scanné ?)")
    store(nb).add_documents(chunks, ids=[hashlib.md5(f"{name}-{i}-{c.page_content}".encode()).hexdigest() for i, c in enumerate(chunks)])
    DATA.joinpath(f"nb_{nb}").mkdir(exist_ok=True)
    if graph_chunks:
        sub = chunks[::max(1, len(chunks) // graph_chunks)][:graph_chunks]
        tfile(nb).write_text(json.dumps([t for t in triplets(nb) if t["source"] != name], ensure_ascii=False), encoding="utf-8")
        bg.add_task(extract, nb, [(c.page_content, name, c.metadata["page"]) for c in sub])  # graphe construit en arrière-plan
    return {"segments": len(chunks), "graph": "en cours" if graph_chunks else "désactivé"}


@app.get("/notebooks/{nb}/documents", tags=["documents"])
def documents(nb: int = Depends(mine)):
    metas = store(nb).get(include=["metadatas"])["metadatas"]
    return {"documents": dict(Counter(m["source"] for m in metas if m)), "relations": len(triplets(nb))}


# ---------- Recherche : RAG + GraphRAG ----------
OVERVIEW = re.compile(r"(r[ée]sum|de quoi (parle|traite)|ce (document|cours|pdf|texte)|principe|principaux|overview|summar|main (idea|point)|about this)", re.I)
FR = {"le", "la", "les", "des", "un", "une", "est", "sont", "quel", "quelle", "comment", "pourquoi", "que", "qui", "et", "du", "ce", "dans", "pour", "sur", "avec", "quoi", "donne", "explique", "résume"}
EN = {"the", "what", "how", "is", "are", "of", "to", "why", "which", "who", "does", "explain", "summarize", "give", "list", "this", "with", "for", "about", "describe"}


def lang(t):
    w = set(re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", t.lower()))
    return "French" if w & FR or re.search(r"[àâçéèêëîïôûùüÿœ]", t.lower()) else ("English" if w & EN else "French")


def overview(nb, flt, k):
    d = store(nb).get(where=flt, include=["documents", "metadatas"]) if flt else store(nb).get(include=["documents", "metadatas"])
    items = sorted(zip(d["documents"], d["metadatas"]), key=lambda x: (x[1]["source"], x[1]["page"]))
    n = len(items)
    return [] if not n else [(items[i][0], items[i][1]) for i in sorted({min(n - 1, int((j + .5) * n / min(k, n))) for j in range(min(k, n))})]


def retrieve(nb, question, hist, k, flt):
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    query = question
    if hist and len(question.split()) <= 6:  # question de suivi : reformulation LangChain (LCEL)
        chain = ChatPromptTemplate.from_template("Historique :\n{h}\n\nQuestion : {q}\nRéécris la question pour qu'elle soit autonome, même langue. Réponds par la question seule.") | llm() | StrOutputParser()
        query = chain.invoke({"h": "\n".join(f"{m['role']}: {m['content'][:300]}" for m in hist[-4:]), "q": question}).strip() or question
    st = store(nb)
    docs = overview(nb, flt, k + 1) if OVERVIEW.search(query) else [(d.page_content, d.metadata) for d in st.similarity_search(query, k=k, filter=flt)]
    trs = [t for t in triplets(nb) if not flt or t["source"] in flt["source"]["$in"]]
    g, qn = graph(trs), f" {norm(query)} "
    seeds = {n for n in g.nodes if len(norm(n)) > 2 and f" {norm(n)} " in qn} or (set(sorted(g.nodes, key=g.degree, reverse=True)[:5]) if OVERVIEW.search(query) else set())
    near = set(seeds)
    for n in seeds:
        near |= set(g.successors(n)) | set(g.predecessors(n))
    ctx, pages = [], Counter()
    for u, v, d in g.edges(data=True):  # GraphRAG : relations et pages liées aux concepts
        if u in seeds or v in seeds:
            ctx.append(f"{u} --{d['r']}--> {v} ({d['source']}, p.{d['page']})")
        if u in near or v in near:
            pages[(d["source"], d["page"])] += 1
    have = {(m["source"], m["page"]) for _, m in docs}
    for (s, p), _ in pages.most_common(6):
        if len(docs) >= k + 2 or (s, p) in have:
            continue
        hit = st.get(where={"$and": [{"source": s}, {"page": p}]}, limit=1)
        if hit["documents"]:
            docs.append((hit["documents"][0], hit["metadatas"][0]))
    return docs, "\n".join(ctx[:12])


class Ask(BaseModel):
    question: str
    k: int = 5
    sources: list[str] | None = None


@app.post("/notebooks/{nb}/chat", tags=["chat"])
def chat(b: Ask, nb: int = Depends(mine)):
    """Réponse en flux (texte), puis un caractère NUL et les références en JSON."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    hist = json.loads(q("SELECT chat FROM nb WHERE id=?", (nb,))[0][0])
    docs, g_ctx = retrieve(nb, b.question, hist, b.k, {"source": {"$in": b.sources}} if b.sources else None)
    src = "\n\n".join(f"[{i + 1}] ({m['source']}, p.{m['page']})\n{t}" for i, (t, m) in enumerate(docs))
    system = (f"You are a research assistant. ALWAYS answer in {lang(b.question)}, the language of the question. Never show reasoning. "
              "Answer only from the SOURCES and GRAPH. Cite sources with [1], [2]... If a question is general, summarize the main ideas. "
              f"If the information is missing, say so.\n\nSOURCES:\n{src}\n\nKNOWLEDGE GRAPH:\n{g_ctx or '(none)'}")
    msgs = [SystemMessage(system)] + [HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]) for m in hist[-6:]] + [HumanMessage(b.question)]
    refs = [f"[{i + 1}] {m['source']}, page {m['page']}" for i, (_, m) in enumerate(docs)] + (["Relations : " + g_ctx.replace("\n", " ; ")] if g_ctx else [])

    def gen():
        out = ""
        for c in llm().stream(msgs):
            out += c.content
            yield c.content
        hist.extend([{"role": "user", "content": b.question}, {"role": "assistant", "content": out, "sources": refs}])
        q("UPDATE nb SET chat=? WHERE id=?", (json.dumps(hist, ensure_ascii=False), nb))
        yield "\x00" + json.dumps(refs, ensure_ascii=False)
    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")


# ---------- Quiz, carte mentale, graphe ----------
class QuizReq(BaseModel):
    n: int = 4
    topic: str = ""
    sources: list[str] | None = None


@app.post("/notebooks/{nb}/quiz", tags=["outils"])
def quiz(b: QuizReq, nb: int = Depends(mine)):
    flt = {"source": {"$in": b.sources}} if b.sources else None
    docs = [d.page_content for d in store(nb).similarity_search(b.topic, k=3, filter=flt)] if b.topic else [t for t, _ in overview(nb, flt, 3)]
    prompt = (f"Crée {b.n + 2} questions à choix multiples en {'français' if lang(b.topic or 'le') == 'French' else 'English'} basées uniquement sur ce contenu, "
              "nouvelles, sans numéro, exactement 4 options, sur des concepts (pas les auteurs). "
              'JSON strict : {"questions": [{"question": "...", "options": ["","","",""], "answer": "<copie exacte de la bonne option>"}]}\n\n' + "\n\n".join(docs)[:2500])
    for _ in range(2):
        try:
            qs, seen = [], set()
            for x in json.loads(llm(True).invoke(prompt).content)["questions"]:
                key = norm(x["question"])
                if x["answer"] in x["options"] and len(x["options"]) >= 4 and key not in seen:
                    seen.add(key); random.shuffle(x["options"]); qs.append(x)
            if qs:
                return qs[:b.n]
        except Exception:
            pass
    raise HTTPException(502, "Quiz invalide, réessayez")


@app.post("/notebooks/{nb}/mindmap", tags=["outils"])
def mindmap(sources: list[str] | None = None, nb: int = Depends(mine)):
    flt = {"source": {"$in": sources}} if sources else None
    d = store(nb).get(where=flt) if flt else store(nb).get()
    first = {}
    for t, m in zip(d["documents"], d["metadatas"]):
        first.setdefault((m["source"], m["page"]), t)
    titles = list(dict.fromkeys(t.strip().split("\n")[0][:60] for _, t in sorted(first.items()) if len(t.strip().split("\n")[0]) > 10))
    if len(titles) < 8:
        titles = [t[:200] for t in d["documents"][::max(1, len(d["documents"]) // 6)][:6]]
    titles = titles[::max(1, -(-len(titles) // 60))]
    prompt = ("Carte mentale d'un document : un titre, 3 à 5 branches, 2 à 4 sous-thèmes par branche, libellés courts en français, "
              "sans doublons, ignore auteurs et exemples. JSON strict : {\"title\": \"...\", \"branches\": [{\"name\": \"...\", \"subtopics\": [\"...\"]}]}\n\n" + "\n".join(titles))
    try:
        return json.loads(llm(True).invoke(prompt).content)
    except Exception:
        raise HTTPException(502, "Carte invalide, réessayez")


@app.get("/notebooks/{nb}/graph", tags=["outils"])
def graph_view(nb: int = Depends(mine)):
    g = graph(triplets(nb))
    top = sorted(g.edges(data=True), key=lambda e: g.degree(e[0]) + g.degree(e[1]), reverse=True)[:60]
    return {"entities": g.number_of_nodes(), "relations": g.number_of_edges(),
            "edges": [{"s": u, "r": d["r"], "o": v, "source": f"{d['source']}, p.{d['page']}"} for u, v, d in top]}


# ---------- Interface web installable (PWA) ----------
STATIC = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/manifest.json", include_in_schema=False)
def manifest():
    return JSONResponse({"name": "Notebook Local", "short_name": "Notebook", "start_url": "/", "display": "standalone",
                         "background_color": "#F5F6F8", "theme_color": "#14293F",
                         "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}]})


@app.get("/icon.svg", include_in_schema=False)
def icon():
    return FileResponse(STATIC / "icon.svg", media_type="image/svg+xml")


@app.get("/sw.js", include_in_schema=False)
def sw():
    return FileResponse(STATIC / "sw.js", media_type="text/javascript")
