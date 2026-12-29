"""Comptes locaux et carnets persistants (SQLite, bibliothèque standard uniquement)."""
import hashlib
import hmac
import os
import pickle
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import streamlit as st

DB_PATH = Path(__file__).parent / "data" / "app.db"


@contextmanager
def db():
    DB_PATH.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    try:
        with con:  # valide la transaction
            con.execute("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, salt BLOB, hash BLOB)")
            con.execute(
                "CREATE TABLE IF NOT EXISTS notebooks "
                "(id INTEGER PRIMARY KEY, owner TEXT, title TEXT, chat BLOB)"
            )
            yield con
    finally:
        con.close()


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def register(name: str, password: str) -> bool:
    salt = os.urandom(16)
    try:
        with db() as con:
            con.execute("INSERT INTO users VALUES (?, ?, ?)", (name, salt, _hash(password, salt)))
        return True
    except sqlite3.IntegrityError:  # nom déjà pris
        return False


def check(name: str, password: str) -> bool:
    with db() as con:
        row = con.execute("SELECT salt, hash FROM users WHERE name = ?", (name,)).fetchone()
    return bool(row) and hmac.compare_digest(row[1], _hash(password, row[0]))


def require_login() -> str:
    """Bloque l'application tant que l'utilisateur n'est pas connecté."""
    if "user" in st.session_state:
        return st.session_state.user

    st.subheader("Connexion à Notebook Local")
    mode = st.radio("Action", ["Se connecter", "Créer un compte"], horizontal=True)
    with st.form("auth"):
        name = st.text_input("Nom d'utilisateur").strip().lower()
        password = st.text_input("Mot de passe", type="password")
        sent = st.form_submit_button("Valider")

    if sent:
        if mode == "Créer un compte":
            if not name or len(password) < 8:
                st.error("Saisissez un nom et un mot de passe d'au moins 8 caractères.")
            elif register(name, password):
                st.session_state.user = name
                st.rerun()
            else:
                st.error("Ce nom est déjà utilisé.")
        elif check(name, password):
            st.session_state.user = name
            st.rerun()
        else:
            st.error("Nom ou mot de passe incorrect.")
    st.stop()


def _create(owner: str) -> None:
    title = st.session_state.get("new_title", "").strip() or "Nouveau carnet"
    with db() as con:
        cur = con.execute("INSERT INTO notebooks (owner, title) VALUES (?, ?)", (owner, title))
    st.session_state.nb_pick = cur.lastrowid
    st.session_state.new_title = ""


def _delete(owner: str, on_delete) -> None:
    on_delete(st.session_state.nb_pick)
    with db() as con:
        con.execute("DELETE FROM notebooks WHERE id = ? AND owner = ?", (st.session_state.nb_pick, owner))
    del st.session_state["nb_pick"]
    st.session_state.pop("nb_loaded", None)


def notebook_sidebar(user: str, on_delete) -> int:
    """Liste les carnets de l'utilisateur et charge la conversation choisie."""
    query = "SELECT id, title FROM notebooks WHERE owner = ? ORDER BY id DESC"
    with db() as con:
        rows = con.execute(query, (user,)).fetchall()
        if not rows:
            con.execute("INSERT INTO notebooks (owner, title) VALUES (?, ?)", (user, "Mon premier carnet"))
            rows = con.execute(query, (user,)).fetchall()
    titles = dict(rows)

    with st.sidebar:
        st.caption(f"Connecté : {user}")
        nb_id = st.selectbox("Carnet", list(titles), format_func=titles.get, key="nb_pick")
        st.text_input("Titre du nouveau carnet", key="new_title")
        st.button("Créer le carnet", on_click=_create, args=(user,))
        st.button("Supprimer ce carnet", on_click=_delete, args=(user, on_delete))
        if st.button("Se déconnecter"):
            st.session_state.clear()
            st.rerun()

    if st.session_state.get("nb_loaded") != nb_id:
        with db() as con:
            row = con.execute(
                "SELECT chat FROM notebooks WHERE id = ? AND owner = ?", (nb_id, user)
            ).fetchone()
        # pickle : on ne relit que ce que l'application a elle-même écrit
        st.session_state.messages = pickle.loads(row[0]) if row and row[0] else []
        st.session_state.pop("quiz", None)
        st.session_state.nb_loaded = nb_id
    return nb_id


def save_chat(nb_id: int) -> None:
    with db() as con:
        con.execute(
            "UPDATE notebooks SET chat = ? WHERE id = ? AND owner = ?",
            (pickle.dumps(st.session_state.messages), nb_id, st.session_state.user),
        )
