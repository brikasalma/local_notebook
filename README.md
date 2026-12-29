# Notebook Local

Assistant documentaire inspiré de NotebookLM : on importe des documents (PDF avec texte, TXT, MD) et on les interroge avec **RAG** et **GraphRAG**. Les modèles tournent en local avec Ollama, sur CPU.

Le dépôt contient deux versions du même projet :

| Dossier | Contenu |
|---|---|
| `streamlit_app/` | Application Streamlit : comptes, carnets, conversation avec références, quiz, notes, graphe, carte mentale |
| `api/` | Backend FastAPI (Swagger sur `/docs`) et interface web installable (PWA) |

## Fonctionnement

1. **Indexation** : extraction page par page, découpage (900 caractères, chevauchement 150), embeddings `nomic-embed-text`, stockage ChromaDB.
2. **GraphRAG** : le LLM extrait des triplets (sujet, relation, objet) en JSON ; ils forment un graphe NetworkX.
3. **Question** : recherche vectorielle, puis ajout de relations et de pages liées aux concepts de la question (graphe) ; les questions de suivi courtes sont reformulées avec une chaîne LangChain.
4. **Réponse** : modèle `qwen2.5:3b` via Ollama, avec références (fichier et page), en français ou en anglais selon la question.

Chaque carnet a son propre corpus, graphe et historique. Les mots de passe sont hachés (scrypt).

## Installation (Windows)

Prérequis : Python 3.12, [Ollama](https://ollama.com).

```
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

**Version Streamlit**
```
cd streamlit_app
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

**Version API**
```
cd api
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```
Application : http://localhost:8000 ; Swagger : http://localhost:8000/docs. Sur téléphone (même Wi-Fi) : `http://ADRESSE_IP_DU_PC:8000`, puis « Ajouter à l'écran d'accueil ».

## Limites

- Pas d'OCR : les PDF scannés ne sont pas lus.
- Petit modèle (3B) : réponses, quiz et carte mentale à vérifier avec les pages citées.
- Graphe partiel et bruité : seuls certains segments sont analysés, sans fusion des entités.
- Lenteur sur CPU.
- Application non publiée sur un store : l'interface web s'installe comme PWA.

## Pistes d'amélioration

Évaluation avec des questions à réponses connues, re-ranking, résolution d'entités, modèle plus grand, application mobile native.