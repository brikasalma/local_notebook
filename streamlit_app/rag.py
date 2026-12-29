"""GraphRAG renforcé : reformulation (LangChain LCEL), passages guidés par le graphe, plan du cours."""
from collections import Counter

import streamlit as st
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

REWRITE = ChatPromptTemplate.from_template(
    "Historique :\n{history}\n\nNouvelle question : {question}\n\n"
    "Réécris la nouvelle question pour qu'elle soit compréhensible sans l'historique, "
    "dans la même langue. Réponds par la question seule."
)


def enhance(base_retrieve, store, llm, get_triplets, norm):
    chain = REWRITE | llm | StrOutputParser()

    def retrieve(question, flt, k):
        query = question
        past = st.session_state.messages[-4:]
        if past and len(question.split()) <= 6:  # question de suivi ("et le plus important ?")
            history = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in past)
            query = chain.invoke({"history": history, "question": question}).strip() or question
        docs = list(base_retrieve(query, flt, k))

        # entités de la question, puis leurs voisines dans le graphe (un saut)
        triplets, q = get_triplets(), f" {norm(query)} "
        seeds = {norm(t[x]) for t in triplets for x in ("s", "o")
                 if len(norm(t[x])) > 2 and f" {norm(t[x])} " in q}
        near = seeds | {norm(t[x]) for t in triplets for x in ("s", "o")
                        if norm(t["s"]) in seeds or norm(t["o"]) in seeds}
        pages = Counter()
        for t in triplets:
            score = (norm(t["s"]) in near) + (norm(t["o"]) in near)
            if score:
                pages[(t["source"], t["page"])] += score

        have = {(d.metadata["source"], d.metadata["page"]) for d in docs}
        added = 0
        for (source, page), _ in pages.most_common():
            if added == 2:
                break
            if (source, page) in have:
                continue
            hit = store.get(where={"$and": [{"source": source}, {"page": page}]}, limit=1)
            if hit["documents"]:
                docs.append(Document(page_content=hit["documents"][0], metadata=hit["metadatas"][0]))
                added += 1
        return docs

    return retrieve


def outline(store, flt):
    """Titres de toutes les pages, regroupés pour la carte mentale."""
    data = store.get(where=flt) if flt else store.get()
    first = {}
    for text, meta in zip(data["documents"], data["metadatas"]):
        first.setdefault((meta["source"], meta["page"]), text)
    titles = []
    for key in sorted(first):
        title = first[key].strip().split("\n")[0].strip()[:60]
        if len(title) > 10 and title not in titles:
            titles.append(title)
    if len(titles) < 8:  # TXT, ou titres absents/répétés : extraits répartis sur tout le texte
        chunks = data["documents"]
        return [Document(page_content=c) for c in chunks[::max(1, len(chunks) // 6)][:6]]
    step = max(1, -(-len(titles) // 60))  # 60 titres au maximum, sur tout le cours
    titles = titles[::step]
    return [Document(page_content="\n".join(titles[i:i + 10])) for i in range(0, len(titles), 10)]
