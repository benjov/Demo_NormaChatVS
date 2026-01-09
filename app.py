import os
import re
import json
import sqlite3
from datetime import datetime
from dateutil import parser as dateparser
from dotenv import load_dotenv

import streamlit as st
from openai import OpenAI

# -----------------------------
# Config
# -----------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
VS_CRITERIOS_ID = os.getenv("VS_CRITERIOS_ID")
VS_ESTADISTICA_ID = os.getenv("VS_ESTADISTICA_ID")

if not OPENAI_API_KEY or not VS_CRITERIOS_ID or not VS_ESTADISTICA_ID:
    st.error("Faltan variables de entorno: OPENAI_API_KEY, VS_CRITERIOS_ID, VS_ESTADISTICA_ID.")
    st.stop()

client = OpenAI(api_key=OPENAI_API_KEY)

MODEL_OPTIONS = [
    "gpt-5.2",
    "gpt-5.1",
    "gpt-5-mini",
    "gpt-5.2-pro",
]

# GPT-5.2 soporta effort 'none' y añade 'xhigh' (según guía); dejamos opciones seguras.  [oai_citation:3‡OpenAI Plataforma](https://platform.openai.com/docs/guides/latest-model?reasoning-effort-mode=responses)
EFFORT_OPTIONS = ["low", "medium", "high"]

# Cache behavior (sin controles UI, minimalista)
CACHE_MAX_TURNS = 15               # cuánto historial de evidencia guardamos
CACHE_DEFAULT_PREV_TURN_TOP_K = 5  # si no hay referencia explícita, cuánta evidencia del turno previo metemos
CACHE_MAX_TOTAL_CRITERIA = 18      # hard cap total para contexto (cache + fresh)
CACHE_MAX_TOTAL_STATS = 40

# -----------------------------
# Persistencia futura (preguntas)
# -----------------------------
#DB_PATH = "questions_log.sqlite3"

#def init_db():
#    conn = sqlite3.connect(DB_PATH)
#    cur = conn.cursor()
#    cur.execute("""
#        CREATE TABLE IF NOT EXISTS questions (
#            id INTEGER PRIMARY KEY AUTOINCREMENT,
#            ts TEXT NOT NULL,
#            session_id TEXT NOT NULL,
#            model TEXT NOT NULL,
#            effort TEXT NOT NULL,
#            query TEXT NOT NULL,
#            used_criteria INTEGER NOT NULL,
#            used_stats INTEGER NOT NULL,
#            used_cached INTEGER NOT NULL
#        )
#    """)
#    conn.commit()
#    conn.close()

#def log_question(session_id: str, model: str, effort: str, query: str,
#                 used_criteria: bool, used_stats: bool, used_cached: bool):
#    conn = sqlite3.connect(DB_PATH)
#    cur = conn.cursor()
#    cur.execute(
#        "INSERT INTO questions (ts, session_id, model, effort, query, used_criteria, used_stats, used_cached) "
#        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
#        (datetime.utcnow().isoformat(), session_id, model, effort, query,
#         int(used_criteria), int(used_stats), int(used_cached))
#    )
#    conn.commit()
#    conn.close()

#init_db()

# -----------------------------
# Heurísticas: router de vector stores
# -----------------------------
# HINTS son una lista de palabras/indicadores que uso como heurística para que el chat decida 
# automáticamente si debe consultar el vector store de criterios jurídicos (el 1) cuando llega una pregunta.
CRITERIA_HINTS = [
    "criterio", "artículo", "lfce", "rlfce", "barrera", "mercado relevante",
    "defensa", "argumento", "eficiencias", "coordinada", "sustitutos", "unilateral"
]
STATS_HINTS = [
    "fecha", "entre", "201", "202", "autoridad", "cofece", "cfc",
    "tipo_procedimiento", "sentido", "multa", "multa", "voto", "agente",
    "concentración no notificada", "resolución", "notificación", "objetada",
    "mercado relevante"
]
# Si una pregunta contiene palabras que aparecen en ambas listas, en el código que te propuse pasa esto:
# 	1.	use_criteria = True (porque encontró al menos un “hint” jurídico)
# 	2.	use_stats = True (porque encontró al menos un “hint” estadístico)
# Resultado: consulta ambos vector stores y luego combina el contexto recuperado en una sola respuesta.

YEAR_RANGE_RE = re.compile(r"(?:entre\s+)?(19\d{2}|20\d{2})\s*(?:y|a|-|hasta)\s*(19\d{2}|20\d{2})", re.IGNORECASE)
SINGLE_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

# referencias conversacionales típicas
REF_PREV_RE = re.compile(r"\b(ese|esa|eso|esos|esas|anterior|anteriores|mismo|misma|mismos|mismas|como dijiste|lo de arriba|lo anterior)\b",
                         re.IGNORECASE)

# patrón genérico de id_expediente (ajusta si tienes formatos adicionales)
ID_EXP_RE = re.compile(r"\b[A-Z]{2,5}-\d{3}-\d{4}\b")

def decide_stores(user_query: str) -> tuple[bool, bool]:
    q = user_query.lower()
    use_criteria = any(h in q for h in CRITERIA_HINTS)
    use_stats = any(h in q for h in STATS_HINTS)

    if "casos" in q and not use_criteria:
        use_stats = True
    if "argument" in q or "defensa" in q:
        use_criteria = True

    if not use_criteria and not use_stats:
        return True, True
    return use_criteria, use_stats

def extract_year_filter(user_query: str):
    m = YEAR_RANGE_RE.search(user_query)
    if m:
        y1, y2 = int(m.group(1)), int(m.group(2))
        return (min(y1, y2), max(y1, y2))

    years = [int(y) for y in SINGLE_YEAR_RE.findall(user_query)]
    if years:
        y = years[0]
        return (y, y)
    return None

def safe_parse_date(value: str):
    if not value or str(value).lower() == "nan":
        return None
    try:
        return dateparser.parse(str(value), dayfirst=True, fuzzy=True)
    except Exception:
        return None

# -----------------------------
# Vector store search
# -----------------------------
def vector_search(vector_store_id: str, query: str, k: int):
    return client.vector_stores.search(
        vector_store_id=vector_store_id,
        query=query,
        max_num_results=k,
        rewrite_query=True
    )

def normalize_vs_item(item):
    parts = []
    for c in getattr(item, "content", []) or []:
        if getattr(c, "type", None) == "text":
            parts.append(getattr(c, "text", "") or "")
    text = "\n".join([p for p in parts if p]).strip()
    return {
        "file_id": getattr(item, "file_id", None),
        "filename": getattr(item, "filename", None),
        "score": getattr(item, "score", None),
        "attributes": getattr(item, "attributes", {}) or {},
        "text": text,
    }

def postfilter_stats_by_year(items, year_filter):
    if not year_filter:
        return items
    ymin, ymax = year_filter
    out = []
    for it in items:
        attrs = it.get("attributes", {})
        dt = safe_parse_date(attrs.get("fecha_resolucion") or attrs.get("fecha_notificacion"))
        if dt and ymin <= dt.year <= ymax:
            out.append(it)
    return out if out else items

def dedupe(items, key_fn):
    seen = set()
    out = []
    for it in items:
        k = key_fn(it)
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out

def item_key(it):
    # prioridad: file_id, luego id_expediente+filename
    a = it.get("attributes", {}) or {}
    return it.get("file_id") or f"{a.get('id_expediente')}::{it.get('filename')}"

# -----------------------------
# Cache de evidencia por sesión (C2)
# -----------------------------
def init_session_state():
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"sess_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # evidence_turns: lista de turnos con evidencia recuperada
    # cada entrada: {"ts", "query", "criteria_items", "stats_items", "used_ids": set([...])}
    if "evidence_turns" not in st.session_state:
        st.session_state.evidence_turns = []

    # índice rápido por id_expediente (para referencias)
    # {"CNT-xxx-xxxx": {"criteria":[...], "stats":[...]}}
    if "evidence_index" not in st.session_state:
        st.session_state.evidence_index = {}

init_session_state()

def update_evidence_cache(query: str, criteria_items: list, stats_items: list):
    # construir set de ids
    used_ids = set()
    for it in (criteria_items or []):
        a = it.get("attributes", {}) or {}
        if a.get("id_expediente"):
            used_ids.add(a["id_expediente"])
    for it in (stats_items or []):
        a = it.get("attributes", {}) or {}
        if a.get("id_expediente"):
            used_ids.add(a["id_expediente"])

    # actualizar índice por id_expediente
    for exp_id in used_ids:
        entry = st.session_state.evidence_index.get(exp_id, {"criteria": [], "stats": []})
        entry["criteria"] = dedupe(entry["criteria"] + [x for x in criteria_items if (x.get("attributes", {}) or {}).get("id_expediente") == exp_id], item_key)
        entry["stats"] = dedupe(entry["stats"] + [x for x in stats_items if (x.get("attributes", {}) or {}).get("id_expediente") == exp_id], item_key)
        st.session_state.evidence_index[exp_id] = entry

    # guardar turno
    st.session_state.evidence_turns.append({
        "ts": datetime.utcnow().isoformat(),
        "query": query,
        "criteria_items": criteria_items,
        "stats_items": stats_items,
        "used_ids": sorted(list(used_ids))
    })

    # recortar historial
    if len(st.session_state.evidence_turns) > CACHE_MAX_TURNS:
        st.session_state.evidence_turns = st.session_state.evidence_turns[-CACHE_MAX_TURNS:]
        # (opcional) podrías también limpiar evidence_index si quieres, pero suele ser útil mantenerlo durante la sesión.

def select_cached_evidence(user_query: str):
    """
    Decide si inyectar evidencia cacheada.
    Regla:
      - Si el usuario referencia "lo anterior" o menciona ids explícitos -> traer esa evidencia.
      - Si no, traer un top-k mínimo del turno anterior para continuidad (muy acotado).
    """
    q = user_query.strip()
    explicit_ids = ID_EXP_RE.findall(q)
    has_ref_prev = bool(REF_PREV_RE.search(q))

    cached_criteria = []
    cached_stats = []

    # Caso 1: ids explícitos
    if explicit_ids:
        for exp_id in explicit_ids:
            entry = st.session_state.evidence_index.get(exp_id)
            if entry:
                cached_criteria.extend(entry.get("criteria", []))
                cached_stats.extend(entry.get("stats", []))
        return cached_criteria, cached_stats, True

    # Caso 2: referencia a "lo anterior"
    if has_ref_prev and st.session_state.evidence_turns:
        last = st.session_state.evidence_turns[-1]
        cached_criteria = (last.get("criteria_items") or [])[:CACHE_DEFAULT_PREV_TURN_TOP_K]
        cached_stats = (last.get("stats_items") or [])[:CACHE_DEFAULT_PREV_TURN_TOP_K]
        return cached_criteria, cached_stats, True

    # Caso 3: continuidad suave (sin referencia explícita): top-k muy pequeño del turno anterior
    if st.session_state.evidence_turns:
        last = st.session_state.evidence_turns[-1]
        cached_criteria = (last.get("criteria_items") or [])[:CACHE_DEFAULT_PREV_TURN_TOP_K]
        cached_stats = (last.get("stats_items") or [])[:CACHE_DEFAULT_PREV_TURN_TOP_K]
        # marcamos como cached aunque no haya referencia, pero será mínimo
        return cached_criteria, cached_stats, True

    return [], [], False

# -----------------------------
# Prompt estricto: solo evidencia recuperada (fresh o cache)
# -----------------------------
SYSTEM_INSTRUCTIONS = """
Eres un chat experto para abogados sobre expedientes de concentraciones (COFECE/CFC) y criterios jurídicos derivados de esos expedientes.
Considera como criterio jurídico al razonamiento o interpretación adoptada por la autoridad que establece una regla, pauta, principio, test o estándar para aplicar, entender o interpretar una norma jurídica y que puede ser orientador para el análisis de casos similares futuros.

REGLA DE ORO (estricta):
- Solo puedes afirmar hechos o conclusiones si están contenidos en el CONTEXTO RECUPERADO que se te entrega en este turno.
- El contexto puede incluir evidencia RECUPERADA AHORA o EVIDENCIA CACHEADA (recuperada de vector stores en turnos previos). Ambas son válidas.
- No uses conocimiento externo, ni supuestos, ni “relleno”.
- No pegues texto completo: resume y parafrasea.

FORMATO DE RESPUESTA (siempre):
1) Respuesta (español, profesional).
2) Expedientes estadísticos utilizados (lista corta; id_expediente + campos clave; NO texto completo).
3) Criterios jurídicos utilizados (lista; nombre_expediente, artículo si existe, páginas/párrafos si existe, y resumen en 1–2 frases).

Si la pregunta pide “argumento/defensa” o "evaluar":
Hechos relevantes del contexto → Criterios aplicables → Línea argumental → Riesgos/limitaciones (solo si el contexto lo soporta).
"""

def compact(text, n=700): ## H0 modificar si las respuestas se descontextualizan
    text = (text or "").strip()
    return text[:n] + ("…" if len(text) > n else "")

def build_context(criteria_fresh, stats_fresh, criteria_cached, stats_cached, dialogue_memory):
    lines = []
    if dialogue_memory:
        lines.append("=== MEMORIA DE DIÁLOGO (NO ES EVIDENCIA) ===")
        lines.append(dialogue_memory)
        lines.append("")

    lines.append("=== CONTEXTO RECUPERADO AHORA: CRITERIOS JURÍDICOS (VECTOR STORE 1) ===")
    for i, it in enumerate(criteria_fresh, start=1):
        a = it.get("attributes", {})
        lines.append(f"[C_NOW_{i}] nombre_expediente: {a.get('nombre_expediente')}")
        lines.append(f"          id_expediente: {a.get('id_expediente')}")
        lines.append(f"          paginas_parrafos: {a.get('paginas_parrafos')}")
        lines.append(f"          article: {a.get('article')}")
        lines.append(f"          excerpt: {compact(it.get('text'))}")
        lines.append("")

    lines.append("=== EVIDENCIA CACHEADA (RECUPERADA DE VECTOR STORES EN TURNOS PREVIOS): CRITERIOS JURÍDICOS ===")
    for i, it in enumerate(criteria_cached, start=1):
        a = it.get("attributes", {})
        lines.append(f"[C_CACHE_{i}] nombre_expediente: {a.get('nombre_expediente')}")
        lines.append(f"            id_expediente: {a.get('id_expediente')}")
        lines.append(f"            paginas_parrafos: {a.get('paginas_parrafos')}")
        lines.append(f"            article: {a.get('article')}")
        lines.append(f"            excerpt: {compact(it.get('text'))}")
        lines.append("")

    lines.append("=== CONTEXTO RECUPERADO AHORA: ESTADÍSTICA DE EXPEDIENTES (VECTOR STORE 2) ===")
    for i, it in enumerate(stats_fresh, start=1):
        a = it.get("attributes", {})
        lines.append(f"[S_NOW_{i}] id_expediente: {a.get('id_expediente')}")
        lines.append(f"          autoridad: {a.get('autoridad')}")
        lines.append(f"          tipo_procedimiento: {a.get('tipo_procedimiento')}")
        lines.append(f"          fecha_notificacion: {a.get('fecha_notificacion')}")
        lines.append(f"          fecha_resolucion: {a.get('fecha_resolucion')}")
        lines.append(f"          sentido_resolucion: {a.get('sentido_resolucion')}")
        lines.append(f"          mercado_relevante: {a.get('mercado_relevante')}")
        lines.append(f"          agentes: {a.get('agentes')}")
        lines.append(f"          excerpt: {compact(it.get('text'))}")
        lines.append("")

    lines.append("=== EVIDENCIA CACHEADA (RECUPERADA DE VECTOR STORES EN TURNOS PREVIOS): ESTADÍSTICA ===")
    for i, it in enumerate(stats_cached, start=1):
        a = it.get("attributes", {})
        lines.append(f"[S_CACHE_{i}] id_expediente: {a.get('id_expediente')}")
        lines.append(f"            autoridad: {a.get('autoridad')}")
        lines.append(f"            tipo_procedimiento: {a.get('tipo_procedimiento')}")
        lines.append(f"            fecha_notificacion: {a.get('fecha_notificacion')}")
        lines.append(f"            fecha_resolucion: {a.get('fecha_resolucion')}")
        lines.append(f"            sentido_resolucion: {a.get('sentido_resolucion')}")
        lines.append(f"            mercado_relevante: {a.get('mercado_relevante')}")
        lines.append(f"            agentes: {a.get('agentes')}")
        lines.append(f"            excerpt: {compact(it.get('text'))}")
        lines.append("")

    return "\n".join(lines)

def build_dialogue_memory(max_user_turns=4):
    """
    Memoria breve de las últimas preguntas del usuario.
    OJO: esto NO es evidencia, solo ayuda al modelo a entender continuidad.
    """
    user_msgs = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    tail = user_msgs[-max_user_turns:]
    if not tail:
        return ""
    out = []
    for i, t in enumerate(tail, start=1):
        out.append(f"- (U{i}) {t}")
    return "\n".join(out)

def generate_answer(model: str, effort: str, user_query: str,
                    criteria_fresh, stats_fresh, criteria_cached, stats_cached, dialogue_memory) -> str:
    context = build_context(criteria_fresh, stats_fresh, criteria_cached, stats_cached, dialogue_memory)
    resp = client.responses.create(
        model=model,
        instructions=SYSTEM_INSTRUCTIONS,
        input=f"CONSULTA DEL USUARIO:\n{user_query}\n\n{context}",
        reasoning={"effort": effort},
    )
    return resp.output_text

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="CNA Mergers Expert Chat", layout="centered")
st.title("COFECE Mergers Expert Chat")

col1, col2 = st.columns([3, 1])
with col1:
    selected_model = st.selectbox("Modelo", MODEL_OPTIONS, index=0)
    selected_effort = st.selectbox("Razonamiento", EFFORT_OPTIONS, index=1)
with col2:
    if st.button("Reiniciar sesión", use_container_width=True):
        st.session_state.messages = []
        st.session_state.evidence_turns = []
        st.session_state.evidence_index = {}
        st.session_state.session_id = f"sess_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
        st.rerun()

# Render historial visible
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

user_query = st.chat_input("Haz una consulta…")
if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    use_criteria, use_stats = decide_stores(user_query)
    year_filter = extract_year_filter(user_query)

    # 1) Seleccionar evidencia cacheada (C2)
    cached_criteria, cached_stats, used_cached = select_cached_evidence(user_query)

    # 2) Recuperación fresh
    criteria_fresh = []
    stats_fresh = []

    if use_criteria:
        raw = vector_search(VS_CRITERIOS_ID, user_query, k=20)
        criteria_fresh = [normalize_vs_item(x) for x in raw.data]

    if use_stats:
        raw = vector_search(VS_ESTADISTICA_ID, user_query, k=50)
        stats_fresh = [normalize_vs_item(x) for x in raw.data]
        stats_fresh = postfilter_stats_by_year(stats_fresh, year_filter)

    # 3) Dedupe + caps combinados (fresh + cache)
    all_criteria = dedupe(criteria_fresh + cached_criteria, item_key)[:CACHE_MAX_TOTAL_CRITERIA]
    all_stats = dedupe(stats_fresh + cached_stats, item_key)[:CACHE_MAX_TOTAL_STATS]

    # Para contexto, separamos “fresh” vs “cache” pero ya deduplicados:
    # (simple: tomamos fresh primero y luego cache hasta completar)
    def take_split(fresh, cached, cap):
        fresh_d = dedupe(fresh, item_key)
        cached_d = [x for x in dedupe(cached, item_key) if item_key(x) not in {item_key(y) for y in fresh_d}]
        fresh_out = fresh_d[:cap]
        remaining = cap - len(fresh_out)
        cached_out = cached_d[:max(0, remaining)]
        return fresh_out, cached_out

    criteria_fresh_out, criteria_cached_out = take_split(criteria_fresh, cached_criteria, CACHE_MAX_TOTAL_CRITERIA)
    stats_fresh_out, stats_cached_out = take_split(stats_fresh, cached_stats, CACHE_MAX_TOTAL_STATS)

    # 4) Guardar turno (C2 cache) usando lo que realmente quedó para el modelo (dedup/caps)
    update_evidence_cache(user_query, criteria_fresh_out + criteria_cached_out, stats_fresh_out + stats_cached_out)

    # 5) Log de pregunta (para futuro)
    #log_question(
    #    session_id=st.session_state.session_id,
    #    model=selected_model,
    #    effort=selected_effort,
    #    query=user_query,
    #    used_criteria=use_criteria,
    #    used_stats=use_stats,
    #    used_cached=used_cached
    #)

    # 6) Generación
    dialogue_memory = build_dialogue_memory(max_user_turns=4)

    with st.chat_message("assistant"):
        try:
            answer = generate_answer(
                model=selected_model,
                effort=selected_effort,
                user_query=user_query,
                criteria_fresh=criteria_fresh_out,
                stats_fresh=stats_fresh_out,
                criteria_cached=criteria_cached_out,
                stats_cached=stats_cached_out,
                dialogue_memory=dialogue_memory
            )
            st.markdown(answer)
        except Exception as e:
            st.error(f"Error al generar respuesta: {e}")
            answer = "No pude generar la respuesta por un error técnico."

    st.session_state.messages.append({"role": "assistant", "content": answer})

    