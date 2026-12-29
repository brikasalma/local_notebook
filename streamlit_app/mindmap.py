"""Onglet Carte mentale : thème central, branches, sous-thèmes."""
import json

import streamlit as st


def _generate(docs, llm):
    ctx = "\n\n".join(d.page_content[:600] for d in docs)
    prompt = (
        "Tu analyses des extraits d'un document. Construis sa carte mentale : un titre, 3 à 5 branches, "
        "2 à 4 sous-thèmes par branche, libellés courts (6 mots maximum). Ignore auteurs et remerciements. "
        "Les phrases, tweets et textes donnés en EXEMPLE ne sont pas des thèmes du document : ignore leur sujet. "
        "Rédige TOUS les libellés en français, même si les extraits sont en anglais "
        "(garde les termes techniques comme RAG, prompting, fine-tuning). "
        'JSON strict : {"title": "...", "branches": [{"name": "...", "subtopics": ["..."]}]}\n\n'
        f"Contenu :\n{ctx}"
    )
    try:
        data = json.loads(llm.invoke(prompt).content)
        branches = [
            {"name": str(b["name"]), "subtopics": [str(s) for s in b.get("subtopics", [])]}
            for b in data["branches"]
        ]
        return {"title": str(data["title"]), "branches": branches} if branches else None
    except Exception:
        return None


def _dot(m):
    def q(x):
        return json.dumps(str(x)[:60], ensure_ascii=False)

    out = ['digraph G { rankdir=LR; bgcolor="transparent"; edge [arrowhead=none]; '
           'node [shape=box, style="rounded,filled", fillcolor="white", fontname="Helvetica"];',
           f'root [label={q(m["title"])}, fillcolor="#1F3A5F", fontcolor="white"];']
    for i, b in enumerate(m["branches"]):
        out.append(f'b{i} [label={q(b["name"])}, fillcolor="#DCE6F2"]; root -> b{i};')
        for j, s in enumerate(b["subtopics"]):
            out.append(f"s{i}_{j} [label={q(s)}]; b{i} -> s{i}_{j};")
    return "\n".join(out) + "}"


def render(folder, active, get_docs, get_llm, ask):
    path = folder / "mindmap.json"
    if st.button("Générer la carte mentale", type="primary", disabled=not active):
        with st.spinner("Génération de la carte"):
            m = _generate(get_docs(), get_llm())
        if m:
            m["docs"] = sorted(active)
            # titre tiré du nom du fichier, pas inventé par le modèle
            m["title"] = active[0].rsplit(".", 1)[0][:50] if len(active) == 1 else "Mes documents"
            path.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
        else:
            st.error("La génération a échoué. Réessayez.")
    if not path.exists():
        st.info("Indexez un document puis générez la carte.")
        return
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("docs") != sorted(active):
        st.warning("Cette carte correspond à une autre sélection de documents.")
    st.graphviz_chart(_dot(m), width="stretch")
    st.caption("Cliquez sur une branche pour obtenir une explication.")
    for i, b in enumerate(m["branches"]):
        if st.button(b["name"], key=f"mm{i}", disabled=not active):
            ask(f"Explique « {b['name']} » dans le contexte de {m['title']}.")
    md = f"# {m['title']}\n" + "".join(
        f"\n## {b['name']}\n" + "".join(f"- {s}\n" for s in b["subtopics"]) for b in m["branches"]
    )
    st.download_button("Télécharger la carte (Markdown)", md, "carte_mentale.md")
