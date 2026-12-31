# -*- coding: utf-8 -*-
"""FastAPI backend pro Projekt Zrcadlo."""

from __future__ import annotations

import base64
import uuid
from datetime import datetime
from typing import Any, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import ai_engine
from . import database as db

app = FastAPI(title="Projekt Zrcadlo API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Záložní krátkodobá paměť na serveru (per user_id), primárně ale přijímáme history z frontendu
_chat_histories: dict[str, list[dict]] = {}
_welcome_context: dict[str, list[str]] = {}

HISTORY_LIMIT = 10


class ChatHistoryItem(BaseModel):
    role: str = Field(..., description="user | assistant")
    content: str = Field(default="", description="Text zprávy")


class ChatRequest(BaseModel):
    user_id: str = Field(..., min_length=1, description="Identifikátor uživatele")
    message: str = Field(default="", description="Zpráva uživatele")
    mode: str = Field(
        default=ai_engine.REZIM_KREATIVNI,
        description="Kreativní parťák | Striktní Trezor (NotebookLM)",
    )
    model: Optional[str] = Field(
        default=None,
        description="Volitelný Gemini model (např. gemini-3.5-flash-lite)",
    )
    history: Optional[list[ChatHistoryItem]] = Field(
        default=None,
        description="Posledních až 10 zpráv konverzace (role/content) z frontendu",
    )
    thread_id: Optional[str] = Field(
        default=None,
        description="ID existujícího vlákna; pokud chybí, vytvoří se nové",
    )
    image_base64: Optional[str] = Field(
        default=None,
        description="Obrázek v Base64 (čistá data bez data: prefixu)",
    )
    image_mime_type: Optional[str] = Field(
        default=None,
        description="MIME typ obrázku, např. image/png",
    )


class ChatResponse(BaseModel):
    user_id: str
    mode: str
    reply: str
    welcome: Optional[str] = None
    thread_id: str


class ThreadSummary(BaseModel):
    thread_id: str
    title: str
    updated_at: str


class ThreadsResponse(BaseModel):
    user_id: str
    threads: list[ThreadSummary]


class ThreadMessage(BaseModel):
    role: str
    text: str
    has_image: bool = False
    timestamp: Optional[str] = None


class ThreadDetailResponse(BaseModel):
    user_id: str
    thread_id: str
    title: str
    updated_at: str
    messages: list[ThreadMessage]


class DeleteThreadResponse(BaseModel):
    ok: bool
    thread_id: str


class MemoryItem(BaseModel):
    id: str
    text: str
    timestamp: Optional[str] = None


class MemoriesResponse(BaseModel):
    user_id: str
    count: int
    memories: list[MemoryItem]


class DeleteMemoryResponse(BaseModel):
    ok: bool
    memory_id: str


def _parse_point_id(memory_id: str) -> str:
    """Upstash Vector používá string ID."""
    return str(memory_id)


@app.on_event("startup")
def startup() -> None:
    # Připraví Upstash Vector — graf i vektory žijí v indexu
    db.init_graph_db()


@app.get("/api/health")
def health():
    return {"status": "ok"}


def _normalizuj_history(
    items: Optional[list[ChatHistoryItem]],
) -> list[dict]:
    """Převede history z requestu na [{role, content}], max HISTORY_LIMIT."""
    if not items:
        return []
    out: list[dict] = []
    for item in items:
        role = (item.role or "").strip().lower()
        if role in ("assistant", "model", "zrcadlo"):
            role = "assistant"
        elif role != "user":
            continue
        content = (item.content or "").strip()
        out.append({"role": role, "content": content})
    return out[-HISTORY_LIMIT:]


def _dekoduj_obrazek(
    image_base64: Optional[str], image_mime_type: Optional[str]
) -> tuple[Optional[bytes], Optional[str]]:
    raw = (image_base64 or "").strip()
    if not raw:
        return None, None
    if "," in raw and raw.lower().startswith("data:"):
        header, raw = raw.split(",", 1)
        if not image_mime_type and ";" in header:
            image_mime_type = header[5:].split(";", 1)[0]
    try:
        data = base64.b64decode(raw, validate=False)
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Neplatný image_base64: {e}"
        ) from e
    if not data:
        raise HTTPException(status_code=400, detail="Obrázek je prázdný.")
    mime = (image_mime_type or "image/jpeg").strip() or "image/jpeg"
    return data, mime


def _thread_history_pro_model(messages: list[dict]) -> list[dict]:
    out = []
    for msg in messages or []:
        role = (msg.get("role") or "").strip().lower()
        if role not in ("user", "assistant"):
            continue
        text = (msg.get("text") or msg.get("content") or "").strip()
        if not text and msg.get("has_image"):
            text = "[přiložený obrázek]"
        if not text:
            continue
        out.append({"role": role, "content": text, "has_image": bool(msg.get("has_image"))})
    return out[-HISTORY_LIMIT:]


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest, background_tasks: BackgroundTasks):
    user_id = req.user_id.strip().lower()
    mode = ai_engine.normalizuj_rezim(req.mode)
    message = (req.message or "").strip()
    image_bytes, image_mime = _dekoduj_obrazek(req.image_base64, req.image_mime_type)
    has_image = image_bytes is not None

    if not user_id:
        raise HTTPException(status_code=400, detail="user_id nesmí být prázdný.")
    if not message and not has_image:
        raise HTTPException(
            status_code=400, detail="Zpráva nebo obrázek nesmí být prázdné."
        )

    thread_id = (req.thread_id or "").strip()
    existujici = None
    if thread_id:
        existujici = db.nacti_vlakno(user_id, thread_id)
        if not existujici:
            print(
                f"[Chat] thread_id={thread_id!r} v DB není — založím vlákno "
                f"s aktuální zprávou (user_id={user_id!r})",
                flush=True,
            )
    else:
        thread_id = str(uuid.uuid4())

    if user_id not in _chat_histories:
        _chat_histories[user_id] = []
    server_historie = _chat_histories[user_id]

    if existujici:
        historie_pro_model = _thread_history_pro_model(existujici.get("messages") or [])
        thread_messages = list(existujici.get("messages") or [])
        thread_title = existujici.get("title") or db.nazev_vlakna_z_zpravy(message, has_image)
        print(
            f"[Chat] pokračuji ve vlákně {thread_id!r} "
            f"({len(historie_pro_model)} zpráv)"
        )
    else:
        client_historie = _normalizuj_history(req.history)
        historie_pro_model = client_historie or list(server_historie)
        thread_messages = []
        thread_title = db.nazev_vlakna_z_zpravy(message, has_image)
        print(f"[Chat] nové vlákno {thread_id!r} title={thread_title!r}")

    welcome_msg = None
    je_prvni_zprava = len(historie_pro_model) == 0
    if je_prvni_zprava and user_id not in _welcome_context:
        _welcome_context[user_id] = db.posledni_vzpominky_texty(user_id, limit=10)
        welcome_msg = ai_engine.uvitaci_zprava(user_id)
        server_historie.append({"role": "assistant", "content": welcome_msg})
        if not thread_messages:
            thread_messages.append(
                {
                    "role": "assistant",
                    "text": welcome_msg,
                    "has_image": False,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                }
            )

    user_text = message or ("[přiložený obrázek]" if has_image else "")
    server_historie.append({"role": "user", "content": user_text})

    try:
        reply = ai_engine.zpracuj_zpravu(
            user_id=user_id,
            message=message,
            mode=mode,
            historie_chatu=historie_pro_model,
            uvitaci_kontext=_welcome_context.get(user_id, []),
            model=req.model,
            je_prvni_zprava=je_prvni_zprava,
            image_bytes=image_bytes,
            image_mime_type=image_mime,
        )
    except ai_engine.GeminiVytizeneError as e:
        print(f"❌ DETEKTOVÁNA CHYBA GEMINI API: {type(e).__name__} - {e}")
        reply = str(e).strip() or ai_engine.HLASKA_API_NEDOSTUPNE
    except Exception as e:
        print(f"❌ DETEKTOVÁNA CHYBA GEMINI API: {type(e).__name__} - {e}")
        if ai_engine.je_prechodna_gemini_chyba(e) or ai_engine.je_rate_limit_429(e):
            reply = ai_engine.HLASKA_API_NEDOSTUPNE
        else:
            server_historie.pop()
            raise HTTPException(
                status_code=500,
                detail=ai_engine.zprava_pro_uzivatele(e),
            )

    now = datetime.now().isoformat(timespec="seconds")
    server_historie.append({"role": "assistant", "content": reply})
    if len(server_historie) > HISTORY_LIMIT + 2:
        _chat_histories[user_id] = server_historie[-(HISTORY_LIMIT + 2) :]

    thread_messages.append(
        {
            "role": "user",
            "text": message,
            "has_image": has_image,
            "timestamp": now,
        }
    )
    thread_messages.append(
        {
            "role": "assistant",
            "text": reply,
            "has_image": False,
            "timestamp": now,
        }
    )
    db.uloz_vlakno(user_id, thread_id, thread_title, thread_messages)

    if message:
        background_tasks.add_task(
            ai_engine.uc_se_na_pozadi,
            message,
            user_id,
            req.model,
        )

    return ChatResponse(
        user_id=user_id,
        mode=mode,
        reply=reply,
        welcome=welcome_msg,
        thread_id=thread_id,
    )


@app.get("/api/threads", response_model=ThreadsResponse)
def list_threads(user_id: str = Query(..., min_length=1)):
    uid = user_id.strip().lower()
    if not uid:
        raise HTTPException(status_code=400, detail="user_id nesmí být prázdný.")
    try:
        raw = db.nacti_vlakna(uid)
    except Exception as e:
        print(f"[API] GET /api/threads chyba: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    threads = [
        ThreadSummary(
            thread_id=t["thread_id"],
            title=t.get("title") or "Nové téma",
            updated_at=t.get("updated_at") or "",
        )
        for t in raw
    ]
    return ThreadsResponse(user_id=uid, threads=threads)


@app.get("/api/threads/{thread_id}", response_model=ThreadDetailResponse)
def get_thread(thread_id: str, user_id: str = Query(..., min_length=1)):
    uid = user_id.strip().lower()
    tid = (thread_id or "").strip()
    if not uid or not tid:
        raise HTTPException(status_code=400, detail="user_id i thread_id jsou povinné.")
    thread = db.nacti_vlakno(uid, tid)
    if not thread:
        raise HTTPException(status_code=404, detail="Vlákno nebylo nalezeno.")
    messages = [
        ThreadMessage(
            role=m.get("role") or "user",
            text=m.get("text") or "",
            has_image=bool(m.get("has_image")),
            timestamp=m.get("timestamp") or None,
        )
        for m in (thread.get("messages") or [])
    ]
    return ThreadDetailResponse(
        user_id=uid,
        thread_id=thread.get("thread_id") or tid,
        title=thread.get("title") or "Nové téma",
        updated_at=thread.get("updated_at") or "",
        messages=messages,
    )


@app.delete("/api/threads/{thread_id}", response_model=DeleteThreadResponse)
def delete_thread(thread_id: str, user_id: str = Query(..., min_length=1)):
    uid = user_id.strip().lower()
    tid = (thread_id or "").strip()
    if not uid or not tid:
        raise HTTPException(status_code=400, detail="user_id i thread_id jsou povinné.")
    ok = db.smaz_vlakno(uid, tid)
    if not ok:
        raise HTTPException(status_code=404, detail="Vlákno nebylo nalezeno.")
    return DeleteThreadResponse(ok=True, thread_id=tid)


@app.get("/api/memories", response_model=MemoriesResponse)
def list_memories(user_id: str = Query(..., min_length=1)):
    uid = user_id.strip().lower()
    if not uid:
        raise HTTPException(status_code=400, detail="user_id nesmí být prázdný.")
    print(f"[API] GET /api/memories user_id={uid!r}")
    try:
        raw = db.seznam_vzpominek_api(uid)
    except Exception as e:
        print(f"[API] GET /api/memories chyba: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    memories = [
        MemoryItem(
            id=m["id"],
            text=m["text"],
            timestamp=m.get("timestamp") or "Neznámé datum",
        )
        for m in raw
    ]
    print(f"[API] GET /api/memories → {len(memories)} položek pro frontend")
    return MemoriesResponse(user_id=uid, count=len(memories), memories=memories)


@app.delete("/api/memories/{memory_id}", response_model=DeleteMemoryResponse)
def delete_memory(
    memory_id: str,
    user_id: str = Query("", description="Volitelné user_id (normalizované)"),
):
    uid = user_id.strip().lower() if user_id else ""
    point_id = _parse_point_id(memory_id)
    print(f"[API] DELETE /api/memories/{memory_id} user_id={uid!r}")
    try:
        db.smaz_vzpominku(point_id, user_id=uid)
    except Exception as e:
        print(f"[API] DELETE memory chyba: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Smazání vzpomínky selhalo: {e}",
        )
    return DeleteMemoryResponse(ok=True, memory_id=str(memory_id))


@app.get("/api/export")
def export_memories(user_id: str = Query(..., min_length=1)):
    uid = user_id.strip().lower()
    if not uid:
        raise HTTPException(status_code=400, detail="user_id nesmí být prázdný.")
    try:
        payload = db.export_vzpominek(uid)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    filename = f"{uid}_zrcadlo_memory.json"
    return JSONResponse(
        content=payload,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
