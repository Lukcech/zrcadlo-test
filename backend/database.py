# -*- coding: utf-8 -*-
"""Práce s Upstash Vector (vektory + graf) — produkční paměť žije v cloudu."""

from __future__ import annotations

from dotenv import load_dotenv
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")
load_dotenv()

import json
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Callable, Optional

from upstash_vector import Index

ROOT = _ROOT
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM_DEFAULT = 768
EMBED_DIM = EMBED_DIM_DEFAULT

MEMORY_TYPE_VECTOR = "vector"
MEMORY_TYPE_GRAPH = "graph"
MEMORY_TYPE_CHAT_THREAD = "chat_thread"

DB_MAX_POKUSU = 3
DB_CEKANI_S = 2
RANGE_LIMIT = 100

_index: Optional[Index] = None
_index_lock = threading.Lock()


class VectorPoint:
    """Jednoduchý bod pro upsert: id + vector + metadata (alias payload)."""

    def __init__(self, id: str, vector: list[float], metadata: dict):
        self.id = id
        self.vector = vector
        self.metadata = metadata
        self.payload = metadata


def _env_upstash() -> tuple[str, str]:
    url = (os.getenv("UPSTASH_VECTOR_REST_URL") or "").strip().strip("'\"")
    token = (os.getenv("UPSTASH_VECTOR_REST_TOKEN") or "").strip().strip("'\"")
    return url, token


def normalizuj_user_id(user_id: str) -> str:
    return (user_id or "").strip().lower()


def uprav_dimensi_vektoru(
    vektor: list[float], cilova_delka: int = EMBED_DIM_DEFAULT
) -> list[float]:
    """
    Matryoshka pojistka: ořízne/doplní vektor na cílovou délku a L2-normalizuje.
    """
    if cilova_delka <= 0:
        raise ValueError(f"Neplatná cílová dimenze: {cilova_delka}")
    values = list(vektor or [])
    if len(values) > cilova_delka:
        values = values[:cilova_delka]
    elif len(values) < cilova_delka:
        values = values + [0.0] * (cilova_delka - len(values))

    norma = sum(x * x for x in values) ** 0.5
    if norma > 0:
        values = [x / norma for x in values]
    else:
        values = [0.0] * cilova_delka
        values[0] = 1.0
    return values


def cilova_dimenze() -> int:
    """Cílová dimenze embeddingů / upsertu (768)."""
    return EMBED_DIM_DEFAULT


def _filter_user_id(user_id: str) -> str:
    uid = normalizuj_user_id(user_id)
    safe = uid.replace("\\", "\\\\").replace("'", "\\'")
    return f"user_id = '{safe}'"


def vytvor_upstash_index() -> Index:
    """
    Připojení VÝHRADNĚ k Upstash Vector.
    Žádný lokální fallback (SQLite / qdrant_db).
    """
    url, token = _env_upstash()
    if not url or not token:
        chybi = []
        if not url:
            chybi.append("UPSTASH_VECTOR_REST_URL")
        if not token:
            chybi.append("UPSTASH_VECTOR_REST_TOKEN")
        msg = (
            "[Upstash] Chybí povinné env proměnné: "
            + ", ".join(chybi)
            + f" (url={url!r}, token_set={bool(token)})"
        )
        print(msg)
        raise RuntimeError(msg)

    print(f"[Upstash] Připojení: {url}")
    try:
        index = Index(url=url, token=token)
        info = index.info()
        dim = getattr(info, "dimension", None)
        count = getattr(info, "vector_count", None)
        print(f"[Upstash] OK — dimension={dim} vector_count={count}")
        if dim and int(dim) != EMBED_DIM_DEFAULT:
            print(
                f"[Upstash] Varování: index dimension={dim}, "
                f"embeddingy posíláme jako {EMBED_DIM_DEFAULT}"
            )
        return index
    except Exception as e:
        print(
            f"[Upstash] PŘIPOJENÍ SELHALO url={url!r}: "
            f"{type(e).__name__}: {e}"
        )
        raise RuntimeError(f"Nepodařilo se připojit k Upstash Vector: {e}") from e


def _je_prechodna_db_chyba(exc: Exception) -> bool:
    text = str(exc).lower()
    nazev = type(exc).__name__.lower()
    kod = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return (
        kod in (429, 503)
        or "429" in text
        or "503" in text
        or "resourceexhausted" in nazev
        or "resource_exhausted" in text
        or "rate limit" in text
        or "quota" in text
        or "timeout" in text
        or "unavailable" in text
    )


def s_opakovanim(fn: Callable, popisek: str = "operace"):
    """Až 3 pokusy s pauzou 2 s při přechodných chybách."""
    posledni = None
    for pokus in range(1, DB_MAX_POKUSU + 1):
        try:
            return fn()
        except Exception as e:
            posledni = e
            if _je_prechodna_db_chyba(e) and pokus < DB_MAX_POKUSU:
                print(
                    f"[DB] {popisek}: přechodná chyba "
                    f"(pokus {pokus}/{DB_MAX_POKUSU}), čekám {DB_CEKANI_S}s"
                )
                time.sleep(DB_CEKANI_S)
                continue
            raise
    raise posledni  # type: ignore[misc]


def get_index() -> Index:
    """Sdílená instance Upstash Index."""
    global _index
    with _index_lock:
        if _index is None:
            _index = vytvor_upstash_index()
        return _index


def init_graph_db() -> None:
    """Startup: ověří Upstash Vector. Graf i vektory žijí v indexu."""
    try:
        get_index()
        print(
            f"[Paměť] init OK backend=upstash vector_size={cilova_dimenze()}"
        )
    except Exception as e:
        print(f"[Paměť] init SELHAL: {type(e).__name__}: {e}")
        raise


def aktualni_razitko() -> str:
    return datetime.now().strftime("%d.%m.%Y %H:%M")


def rozdel_razitko_a_text(text: str) -> tuple[str, str]:
    if text.startswith("[") and "]" in text:
        konec = text.find("]")
        return text[1:konec], text[konec + 1 :].lstrip()
    return "—", text


def _jednotkovy_vektor() -> list[float]:
    """
    Platný jednotkový vektor délky 768 pro záznamy bez reálného embeddingu
    (chat_thread, graph). Upstash COSINE odmítá nulový vektor.
    """
    return [1.0] + [0.0] * (EMBED_DIM_DEFAULT - 1)


def _placeholder_vector() -> list[float]:
    """Alias: jednotkový vektor pro graph body bez embeddingu."""
    return _jednotkovy_vektor()


def _meta(obj: Any) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    meta = getattr(obj, "metadata", None)
    return meta if isinstance(meta, dict) else {}


def _payload_user_id(payload: dict) -> str:
    if not payload:
        return ""
    val = payload.get("user_id", payload.get("user", ""))
    return str(val).strip().lower() if val is not None else ""


def _payload_memory_type(payload: dict) -> str:
    if not payload:
        return MEMORY_TYPE_VECTOR
    if "memory_type" not in payload or payload.get("memory_type") in (None, ""):
        return MEMORY_TYPE_VECTOR
    val = payload.get("memory_type")
    if val == MEMORY_TYPE_GRAPH:
        return MEMORY_TYPE_GRAPH
    if val == MEMORY_TYPE_CHAT_THREAD:
        return MEMORY_TYPE_CHAT_THREAD
    return MEMORY_TYPE_VECTOR


def _payload_text(payload: dict) -> str:
    if not payload:
        return ""
    for key in (
        "text",
        "content",
        "memory",
        "message",
        "msg",
        "body",
        "value",
        "fact",
    ):
        val = payload.get(key)
        if val is not None and str(val).strip():
            return str(val)
    sub = payload.get("subject")
    rel = payload.get("relation")
    obj = payload.get("object")
    if sub and rel and obj:
        return f"[{sub}] -> ({rel}) -> [{obj}]"
    for val in payload.values():
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _payload_timestamp(payload: dict, text_val: str) -> str:
    if payload:
        if _payload_memory_type(payload) == MEMORY_TYPE_GRAPH:
            return "Graf"
        ts = payload.get("timestamp") or payload.get("created_at") or payload.get("date")
        if ts:
            return str(ts)
    razitko, _ = rozdel_razitko_a_text(text_val)
    if razitko and razitko != "—":
        return razitko
    return "Neznámé datum"


def _item_id(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("id", ""))
    return str(getattr(item, "id", ""))


def _query_hits(res: Any) -> list:
    if res is None:
        return []
    if isinstance(res, list):
        return res
    for attr in ("vectors", "results", "matches"):
        val = getattr(res, attr, None)
        if val:
            return list(val)
    try:
        return list(res)
    except TypeError:
        return []


def _range_page(res: Any) -> tuple[list, str]:
    if res is None:
        return [], ""
    vectors = getattr(res, "vectors", None)
    if vectors is None and isinstance(res, dict):
        vectors = res.get("vectors") or []
        cursor = res.get("next_cursor") or res.get("nextCursor") or ""
        return list(vectors or []), str(cursor or "")
    cursor = getattr(res, "next_cursor", None) or getattr(res, "nextCursor", None) or ""
    return list(vectors or []), str(cursor)


def _items_na_zaznamy(items: list, uid: str) -> list[dict]:
    zaznamy = []
    for item in items:
        payload = _meta(item)
        if _payload_user_id(payload) != uid:
            continue
        mtype = _payload_memory_type(payload)
        # chat_thread není paměťová položka pro Správu paměti / chat kontext
        if mtype == MEMORY_TYPE_CHAT_THREAD:
            continue
        text_val = _payload_text(payload)
        if not text_val:
            continue
        zaznamy.append(
            {
                "id": _item_id(item),
                "text": text_val,
                "timestamp": _payload_timestamp(payload, text_val),
                "user_id": _payload_user_id(payload) or uid,
                "memory_type": mtype,
            }
        )
    return zaznamy


def _range_vsechny() -> list:
    """Načte všechny vektory z indexu přes stránkovaný range."""
    index = get_index()
    body = []
    cursor = ""
    while True:
        res = index.range(
            cursor=cursor,
            limit=RANGE_LIMIT,
            include_vectors=False,
            include_metadata=True,
        )
        vectors, next_cursor = _range_page(res)
        body.extend(vectors)
        if not next_cursor:
            break
        cursor = next_cursor
    return body


def nacti_vzpominky_uzivatele(user_id: str) -> list[dict]:
    """Načte VŠECHNY paměťové body (vector + graph) pro user_id z Upstash."""
    uid = normalizuj_user_id(user_id)
    if not uid:
        return []

    try:
        # Primárně range + filtr user_id (všechny záznamy, vector i graph)
        try:
            vse = s_opakovanim(_range_vsechny, popisek="range memories")
            print(f"[Upstash] range celkem bodů: {len(vse)}")
            zaznamy = _items_na_zaznamy(vse, uid)
            if zaznamy:
                print(
                    f"[Upstash] nacti_vzpominky range OK user_id={uid!r} "
                    f"count={len(zaznamy)}"
                )
                return zaznamy
        except Exception as e:
            print(
                f"[Upstash] range memories selhalo user_id={uid!r}: "
                f"{type(e).__name__}: {e} — zkouším query"
            )

        dummy = _placeholder_vector()
        res = s_opakovanim(
            lambda: get_index().query(
                vector=dummy,
                top_k=1000,
                include_metadata=True,
                filter=_filter_user_id(uid),
            ),
            popisek="query memories uživatele",
        )
        zaznamy = _items_na_zaznamy(_query_hits(res), uid)
        print(
            f"[Upstash] nacti_vzpominky query user_id={uid!r} count={len(zaznamy)}"
        )
        return zaznamy
    except Exception as e:
        print(
            f"[Upstash] nacti_vzpominky_uzivatele SELHALO user_id={uid!r}: "
            f"{type(e).__name__}: {e}"
        )
        return []


def smaz_vzpominku(point_id, user_id: str = "") -> None:
    """Smaže bod z Upstash Vector (vector i graph)."""
    uid = normalizuj_user_id(user_id)
    pid = str(point_id)
    if pid.startswith("graph-") and pid[6:].isdigit():
        raise ValueError(
            f"Legacy graph id {pid!r} už není podporováno — "
            "smaž položku s UUID z Upstash."
        )

    def _delete():
        index = get_index()
        try:
            fetched = index.fetch(ids=[pid], include_metadata=True)
            hits = fetched if isinstance(fetched, list) else getattr(fetched, "vectors", None) or []
            if hits and hits[0] is not None:
                print(
                    f"[Upstash] DELETE id={pid} metadata={_meta(hits[0])} "
                    f"req_user={uid!r}"
                )
        except Exception as e:
            print(f"[Upstash] fetch před smazáním: {type(e).__name__}: {e}")

        res = index.delete(ids=[pid])
        deleted = getattr(res, "deleted", res)
        print(f"[Upstash] DELETE OK id={pid} deleted={deleted}")

    s_opakovanim(_delete, popisek="mazání vzpomínky")


def _format_vzpominka_pro_frontend(zaznam: dict) -> dict:
    """Formát {id, text, timestamp} očekávaný MemoryTab."""
    text_val = zaznam.get("text", "") or ""
    mtype = zaznam.get("memory_type") or MEMORY_TYPE_VECTOR
    if mtype == MEMORY_TYPE_GRAPH:
        display_text = text_val
        timestamp = "Graf"
    else:
        razitko, text_bez = rozdel_razitko_a_text(text_val)
        display_text = text_bez if razitko != "—" else text_val
        timestamp = (
            zaznam.get("timestamp")
            or _payload_timestamp({}, text_val)
            or "Neznámé datum"
        )
    return {
        "id": str(zaznam.get("id", "")),
        "text": display_text,
        "timestamp": timestamp,
    }


def seznam_vzpominek_api(user_id: str = "") -> list[dict]:
    """
    GET /api/memories — vše z Upstash pro user_id (vector + graph).
    Vrací [{id, text, timestamp}] pro frontend.
    """
    uid = normalizuj_user_id(user_id)
    if not uid:
        return []

    print(f"[Paměť] GET memories z Upstash user_id={uid!r}")
    zaznamy = nacti_vzpominky_uzivatele(uid)
    vysledek = [_format_vzpominka_pro_frontend(z) for z in zaznamy]
    n_vec = sum(1 for z in zaznamy if z.get("memory_type") != MEMORY_TYPE_GRAPH)
    n_graf = sum(1 for z in zaznamy if z.get("memory_type") == MEMORY_TYPE_GRAPH)
    print(
        f"[Paměť] Memories pro frontend: {len(vysledek)} "
        f"(vector={n_vec}, graph={n_graf})"
    )
    return vysledek


def export_vzpominek(user_id: str) -> dict:
    uid = normalizuj_user_id(user_id)
    memories = seznam_vzpominek_api(uid)
    return {
        "user_id": uid,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(memories),
        "memories": memories,
    }


def uloz_vektory(body: list, user_id: str = "") -> bool:
    """Uloží body do Upstash Vector. Vrací True při úspěchu."""
    uid = normalizuj_user_id(user_id)
    if not body:
        print(f"[Upstash] uloz_vektory: prázdný seznam bodů user_id={uid!r}")
        return False

    vectors = []
    point_ids = []
    types = []
    dim = cilova_dimenze()
    for p in body:
        pid = str(getattr(p, "id", "") or uuid.uuid4())
        vec = uprav_dimensi_vektoru(list(getattr(p, "vector", []) or []), dim)
        meta = dict(getattr(p, "metadata", None) or getattr(p, "payload", None) or {})
        meta["user_id"] = normalizuj_user_id(meta.get("user_id") or uid)
        if not meta.get("memory_type"):
            meta["memory_type"] = MEMORY_TYPE_VECTOR
        vectors.append((pid, vec, meta))
        point_ids.append(pid)
        types.append(meta.get("memory_type", MEMORY_TYPE_VECTOR))

    print(
        f"[Upstash] UPSERT start user_id={uid!r} bodů={len(vectors)} "
        f"types={types} ids={point_ids}"
    )

    def _uloz():
        get_index().upsert(vectors=vectors)
        try:
            fetched = get_index().fetch(ids=[vectors[0][0]], include_metadata=True)
            hits = fetched if isinstance(fetched, list) else getattr(fetched, "vectors", None) or []
            if hits and hits[0] is not None:
                print(
                    f"[Upstash] UPSERT ověřeno fetch id={vectors[0][0]} "
                    f"metadata={_meta(hits[0])}"
                )
            else:
                print(
                    f"[Upstash] UPSERT varování: fetch prázdný "
                    f"id={vectors[0][0]} user_id={uid!r}"
                )
        except Exception as e:
            print(
                f"[Upstash] UPSERT fetch-ověření selhalo user_id={uid!r}: "
                f"{type(e).__name__}: {e}"
            )
        return True

    try:
        s_opakovanim(_uloz, popisek="uložení vektorů")
        print(f"[Upstash] UPSERT ÚSPĚCH user_id={uid!r} bodů={len(vectors)}")
        return True
    except Exception as e:
        print(
            f"[Upstash] UPSERT SELHAL user_id={uid!r} bodů={len(vectors)}: "
            f"{type(e).__name__}: {e}"
        )
        return False


def hledej_vzpominky(vektor: list[float], user_id: str, limit: int = 10) -> list[str]:
    """Sémantické vyhledávání — jen vector (ne graph) pro user_id."""
    uid = normalizuj_user_id(user_id)
    query_vec = uprav_dimensi_vektoru(vektor, cilova_dimenze())

    try:
        res = s_opakovanim(
            lambda: get_index().query(
                vector=query_vec,
                top_k=max(limit * 3, limit),
                include_metadata=True,
                filter=_filter_user_id(uid),
            ),
            popisek="vyhledávání vzpomínek",
        )
        texts = []
        for hit in _query_hits(res):
            payload = _meta(hit)
            mtype = _payload_memory_type(payload)
            if mtype in (MEMORY_TYPE_GRAPH, MEMORY_TYPE_CHAT_THREAD):
                continue
            t = _payload_text(payload)
            if t:
                texts.append(t)
            if len(texts) >= limit:
                break
        print(f"[Upstash] hledej user_id={uid!r} hits={len(texts)}")
        return texts
    except Exception as e:
        print(
            f"[Upstash] Vyhledávání SELHALO user_id={uid!r}: "
            f"{type(e).__name__}: {e}"
        )
        return []


def nacti_graf(user_id: str) -> list[str]:
    """Grafové vazby z Upstash (memory_type=graph) pro chat prompt."""
    uid = normalizuj_user_id(user_id)
    if not uid:
        return []

    try:
        zaznamy = nacti_vzpominky_uzivatele(uid)
        texts = [
            z.get("text", "")
            for z in zaznamy
            if z.get("memory_type") == MEMORY_TYPE_GRAPH and z.get("text")
        ]
        print(f"[Upstash] nacti_graf user_id={uid!r} count={len(texts)}")
        return texts
    except Exception as e:
        print(f"[Upstash] nacti_graf SELHAL user_id={uid!r}: {type(e).__name__}: {e}")
        return []


def uloz_trojice(user_id: str, trojice: list[dict]) -> bool:
    """Uloží grafové trojice do Upstash jako body s memory_type=graph."""
    uid = normalizuj_user_id(user_id)
    if not trojice:
        return True

    body = []
    for t in trojice:
        sub = (t.get("subject") or "").lower().strip()
        rel = (t.get("relation") or "").lower().strip()
        obj = (t.get("object") or "").lower().strip()
        if not (sub and rel and obj):
            continue
        body.append(
            vytvor_graph_point(
                vektor=_placeholder_vector(),
                user_id=uid,
                subject=sub,
                relation=rel,
                object_=obj,
            )
        )

    if not body:
        print(f"[Graf] žádné platné triples user_id={uid!r}")
        return False

    ok = uloz_vektory(body, user_id=uid)
    print(
        f"[Graf] Upstash graph upsert user_id={uid!r} "
        f"triples={len(body)} ok={ok}"
    )
    return ok


def posledni_vzpominky_texty(user_id: str, limit: int = 10) -> list[str]:
    """Poslední vektorové vzpomínky (bez graph) pro uvítací kontext."""
    vse = nacti_vzpominky_uzivatele(user_id)
    vektory = [
        z
        for z in vse
        if z.get("memory_type") not in (MEMORY_TYPE_GRAPH, MEMORY_TYPE_CHAT_THREAD)
    ]

    def _sort_key(zaznam):
        razitko, _ = rozdel_razitko_a_text(zaznam.get("text", ""))
        try:
            return datetime.strptime(razitko, "%d.%m.%Y %H:%M")
        except Exception:
            return datetime.min

    serazene = sorted(vektory, key=_sort_key)
    return [z.get("text", "") for z in serazene[-limit:] if z.get("text")]


def vytvor_point(vektor: list[float], text: str, user_id: str):
    uid = normalizuj_user_id(user_id)
    vec = uprav_dimensi_vektoru(vektor, cilova_dimenze())
    return VectorPoint(
        id=str(uuid.uuid4()),
        vector=vec,
        metadata={
            "text": text,
            "user_id": uid,
            "memory_type": MEMORY_TYPE_VECTOR,
            "timestamp": aktualni_razitko(),
        },
    )


def vytvor_graph_point(
    vektor: list[float],
    user_id: str,
    subject: str,
    relation: str,
    object_: str,
):
    uid = normalizuj_user_id(user_id)
    raw = vektor if vektor else _placeholder_vector()
    vec = uprav_dimensi_vektoru(raw, cilova_dimenze())
    text = f"[{subject}] -> ({relation}) -> [{object_}]"
    return VectorPoint(
        id=str(uuid.uuid4()),
        vector=vec,
        metadata={
            "text": text,
            "user_id": uid,
            "memory_type": MEMORY_TYPE_GRAPH,
            "subject": subject,
            "relation": relation,
            "object": object_,
            "timestamp": "Graf",
        },
    )


def _thread_vector_id(thread_id: str) -> str:
    return str(thread_id or "").strip()


def thread_storage_id(user_id: str, thread_id: str) -> str:
    """Stabilní Upstash ID vlákna: thread:{user_id}:{thread_id}."""
    uid = normalizuj_user_id(user_id)
    tid = _thread_vector_id(thread_id)
    return f"thread:{uid}:{tid}"


def _parse_messages_json(raw: Any) -> list[dict]:
    if isinstance(raw, list):
        data = raw
    elif isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []
    else:
        return []
    out = []
    for item in data or []:
        if not isinstance(item, dict):
            continue
        role = (item.get("role") or "").strip().lower()
        if role in ("assistant", "model", "zrcadlo"):
            role = "assistant"
        elif role != "user":
            continue
        text = item.get("text")
        if text is None:
            text = item.get("content") or ""
        out.append(
            {
                "role": role,
                "text": str(text),
                "has_image": bool(item.get("has_image")),
                "timestamp": str(item.get("timestamp") or ""),
            }
        )
    return out


def _thread_z_item(item: Any) -> Optional[dict]:
    payload = _meta(item)
    if _payload_memory_type(payload) != MEMORY_TYPE_CHAT_THREAD:
        return None
    thread_id = str(payload.get("thread_id") or _item_id(item) or "").strip()
    if not thread_id:
        return None
    return {
        "id": _item_id(item) or thread_id,
        "thread_id": thread_id,
        "user_id": _payload_user_id(payload),
        "title": str(payload.get("title") or "Nové téma"),
        "updated_at": str(payload.get("updated_at") or ""),
        "messages": _parse_messages_json(payload.get("messages_json")),
    }


def nacti_vlakna(user_id: str) -> list[dict]:
    """Seznam chat_thread záznamů uživatele, nejnovější první."""
    uid = normalizuj_user_id(user_id)
    if not uid:
        return []
    try:
        vse = s_opakovanim(_range_vsechny, popisek="range threads")
    except Exception as e:
        print(f"[Threads] range SELHAL user_id={uid!r}: {type(e).__name__}: {e}")
        return []

    vlakna = []
    for item in vse:
        thread = _thread_z_item(item)
        if not thread or thread.get("user_id") != uid:
            continue
        vlakna.append(
            {
                "thread_id": thread["thread_id"],
                "title": thread["title"],
                "updated_at": thread["updated_at"],
            }
        )

    def _sort_key(t):
        raw = t.get("updated_at") or ""
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except Exception:
            return datetime.min

    vlakna.sort(key=_sort_key, reverse=True)
    print(f"[Threads] list user_id={uid!r} count={len(vlakna)}")
    return vlakna


def _fetch_thread_by_ids(ids: list[str], uid: str) -> Optional[dict]:
    """Přímý fetch podle Upstash ID — nezávislý na vektorovém search."""
    wanted = [i for i in ids if i]
    if not wanted:
        return None
    fetched = s_opakovanim(
        lambda: get_index().fetch(ids=wanted, include_metadata=True),
        popisek="fetch thread",
    )
    hits = fetched if isinstance(fetched, list) else []
    for hit in hits:
        if hit is None:
            continue
        thread = _thread_z_item(hit)
        if thread and thread.get("user_id") == uid:
            return thread
    return None


def nacti_vlakno(user_id: str, thread_id: str) -> Optional[dict]:
    """Načte jedno vlákno přes index.fetch. None pokud neexistuje / cizí user."""
    uid = normalizuj_user_id(user_id)
    tid = _thread_vector_id(thread_id)
    if not uid or not tid:
        return None
    storage_id = thread_storage_id(uid, tid)
    try:
        # Nové ID + zpětná kompatibilita se starým záznamem pod holým thread_id
        thread = _fetch_thread_by_ids([storage_id, tid], uid)
        if thread:
            print(
                f"[Threads] FETCH OK user_id={uid!r} thread_id={tid!r} "
                f"storage_id={thread.get('id')!r}",
                flush=True,
            )
            return thread
        print(
            f"[Threads] FETCH miss user_id={uid!r} thread_id={tid!r} "
            f"ids={[storage_id, tid]!r}",
            flush=True,
        )
    except Exception as e:
        print(
            f"[Threads] fetch {storage_id!r} selhalo: {type(e).__name__}: {e}",
            flush=True,
        )
    return None


def uloz_vlakno(
    user_id: str,
    thread_id: str,
    title: str,
    messages: list[dict],
) -> bool:
    """Uloží / přepíše chat_thread v Upstash (jednotkový vektor 768)."""
    uid = normalizuj_user_id(user_id)
    tid = _thread_vector_id(thread_id)
    if not uid or not tid:
        return False

    storage_id = thread_storage_id(uid, tid)
    updated_at = datetime.now().isoformat(timespec="seconds")
    bezpecne_zpravy = _parse_messages_json(messages)
    metadata = {
        "memory_type": MEMORY_TYPE_CHAT_THREAD,
        "user_id": uid,
        "thread_id": tid,
        "title": (title or "Nové téma")[:45],
        "updated_at": updated_at,
        "messages_json": json.dumps(bezpecne_zpravy, ensure_ascii=False),
    }
    vector = _jednotkovy_vektor()

    def _uloz():
        return get_index().upsert(vectors=[(storage_id, vector, metadata)])

    try:
        vysledek = s_opakovanim(_uloz, popisek="upsert thread")
        print(
            f"[Threads] UPSERT OK user_id={uid!r} thread_id={tid!r} "
            f"storage_id={storage_id!r} msgs={len(bezpecne_zpravy)} "
            f"title={metadata['title']!r} result={vysledek!r}",
            flush=True,
        )
        return True
    except Exception as e:
        print(
            f"[Threads] UPSERT SELHAL user_id={uid!r} thread_id={tid!r} "
            f"storage_id={storage_id!r}: {type(e).__name__}: {e}",
            flush=True,
        )
        return False


def smaz_vlakno(user_id: str, thread_id: str) -> bool:
    """Smaže chat_thread, jen pokud patří danému user_id."""
    uid = normalizuj_user_id(user_id)
    thread = nacti_vlakno(uid, thread_id)
    if not thread:
        return False
    ids = []
    for candidate in (
        thread.get("id"),
        thread_storage_id(uid, thread_id),
        _thread_vector_id(thread_id),
    ):
        cid = str(candidate or "").strip()
        if cid and cid not in ids:
            ids.append(cid)
    try:
        s_opakovanim(
            lambda: get_index().delete(ids=ids),
            popisek="delete thread",
        )
        print(
            f"[Threads] DELETE OK user_id={uid!r} thread_id={thread_id!r} ids={ids!r}",
            flush=True,
        )
        return True
    except Exception as e:
        print(
            f"[Threads] DELETE SELHAL user_id={uid!r} thread_id={thread_id!r}: "
            f"{type(e).__name__}: {e}"
        )
        return False


def nazev_vlakna_z_zpravy(message: str, has_image: bool = False) -> str:
    text = (message or "").strip().replace("\n", " ")
    if not text:
        text = "Obrázek" if has_image else "Nové téma"
    return text[:45]
