"""Repositories: the only place that knows SQL. Each takes a Database and returns plain dicts."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from .db import Database


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_id() -> str:
    return uuid.uuid4().hex[:16]


class TranscriptRepository:
    def __init__(self, db: Database):
        self.db = db

    def create(self, *, video_id, title, channel_title, source, language, segments, text, content_hash,
               has_timestamps, duration_seconds) -> dict:
        tid = _new_id()
        with self.db.session() as c:
            c.execute(
                "INSERT INTO transcripts (id, video_id, title, channel_title, source, language, segments_json, text,"
                " has_timestamps, char_count, segment_count, duration_seconds, content_hash, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (tid, video_id, title, channel_title, source, language, json.dumps(segments, ensure_ascii=False), text,
                 int(has_timestamps), len(text), len(segments), duration_seconds, content_hash, _now()))
        return self.get(tid)

    @staticmethod
    def _row(r, include_content: bool) -> dict:
        d = {k: r[k] for k in ("id", "video_id", "title", "channel_title", "source", "language", "char_count",
                               "segment_count", "duration_seconds", "content_hash", "created_at")}
        d["has_timestamps"] = bool(r["has_timestamps"])
        if include_content:
            d["segments"] = json.loads(r["segments_json"])
            d["text"] = r["text"]
        return d

    def get(self, tid: str, include_content: bool = True) -> dict | None:
        with self.db.session() as c:
            r = c.execute("SELECT * FROM transcripts WHERE id=?", (tid,)).fetchone()
        return self._row(r, include_content) if r else None

    def list(self, limit: int = 100) -> list[dict]:
        with self.db.session() as c:
            rows = c.execute("SELECT * FROM transcripts ORDER BY created_at DESC, rowid DESC LIMIT ?",
                             (limit,)).fetchall()
            counts = {r["transcript_id"]: r["n"] for r in c.execute(
                "SELECT transcript_id, COUNT(*) n FROM materials GROUP BY transcript_id")}
        out = []
        for r in rows:
            d = self._row(r, False)
            d["materials_count"] = counts.get(d["id"], 0)
            out.append(d)
        return out

    def delete(self, tid: str) -> bool:
        with self.db.session() as c:
            return c.execute("DELETE FROM transcripts WHERE id=?", (tid,)).rowcount > 0

    def count(self) -> int:
        with self.db.session() as c:
            return c.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0]


class MaterialRepository:
    def __init__(self, db: Database):
        self.db = db

    def create(self, *, transcript_id, kind, params, result, provider, model, meta) -> dict:
        mid = _new_id()
        with self.db.session() as c:
            c.execute("INSERT INTO materials (id, transcript_id, kind, params_json, result_json, provider, model,"
                      " meta_json, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                      (mid, transcript_id, kind, json.dumps(params), json.dumps(result, ensure_ascii=False),
                       provider, model, json.dumps(meta, ensure_ascii=False), _now()))
        return self.get(mid)

    @staticmethod
    def _row(r, include_result=True) -> dict:
        d = {"id": r["id"], "transcript_id": r["transcript_id"], "kind": r["kind"], "provider": r["provider"],
             "model": r["model"], "created_at": r["created_at"], "params": json.loads(r["params_json"]),
             "meta": json.loads(r["meta_json"])}
        if include_result:
            d["result"] = json.loads(r["result_json"])
        return d

    def get(self, mid: str) -> dict | None:
        with self.db.session() as c:
            r = c.execute("SELECT * FROM materials WHERE id=?", (mid,)).fetchone()
        return self._row(r) if r else None

    def list_for_transcript(self, tid: str) -> list[dict]:
        with self.db.session() as c:
            rows = c.execute("SELECT * FROM materials WHERE transcript_id=? ORDER BY created_at DESC, rowid DESC",
                             (tid,)).fetchall()
        return [self._row(r, include_result=False) for r in rows]

    def delete(self, mid: str) -> bool:
        with self.db.session() as c:
            return c.execute("DELETE FROM materials WHERE id=?", (mid,)).rowcount > 0

    def count(self) -> int:
        with self.db.session() as c:
            return c.execute("SELECT COUNT(*) FROM materials").fetchone()[0]


class AnalysisRunRepository:
    def __init__(self, db: Database):
        self.db = db

    def create(self, *, kind, topic, params, summary, result) -> str:
        rid = _new_id()
        with self.db.session() as c:
            c.execute("INSERT INTO analysis_runs (id, kind, topic, params_json, summary_json, result_json, created_at)"
                      " VALUES (?,?,?,?,?,?,?)",
                      (rid, kind, topic, json.dumps(params, default=str), json.dumps(summary, default=str),
                       json.dumps(result, default=str), _now()))
        return rid

    def list(self, limit: int = 20, kind: str | None = None) -> list[dict]:
        q, args = "SELECT id, kind, topic, params_json, summary_json, created_at FROM analysis_runs", []
        if kind:
            q += " WHERE kind=?"
            args.append(kind)
        q += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args.append(limit)
        with self.db.session() as c:
            rows = c.execute(q, args).fetchall()
        return [{"id": r["id"], "kind": r["kind"], "topic": r["topic"], "params": json.loads(r["params_json"]),
                 "summary": json.loads(r["summary_json"]), "created_at": r["created_at"]} for r in rows]

    def get(self, rid: str) -> dict | None:
        with self.db.session() as c:
            r = c.execute("SELECT * FROM analysis_runs WHERE id=?", (rid,)).fetchone()
        if not r:
            return None
        return {"id": r["id"], "kind": r["kind"], "topic": r["topic"], "params": json.loads(r["params_json"]),
                "summary": json.loads(r["summary_json"]), "result": json.loads(r["result_json"]),
                "created_at": r["created_at"]}

    def latest(self, kind: str) -> dict | None:
        rows = self.list(limit=1, kind=kind)
        return rows[0] if rows else None

    def delete(self, rid: str) -> bool:
        with self.db.session() as c:
            return c.execute("DELETE FROM analysis_runs WHERE id=?", (rid,)).rowcount > 0


class TokenRepository:
    def __init__(self, db: Database):
        self.db = db

    def save(self, provider: str, token_enc: bytes, scopes: str, account_hint: str | None) -> None:
        with self.db.session() as c:
            c.execute("INSERT INTO oauth_tokens (provider, token_enc, scopes, account_hint, updated_at)"
                      " VALUES (?,?,?,?,?) ON CONFLICT(provider) DO UPDATE SET token_enc=excluded.token_enc,"
                      " scopes=excluded.scopes, account_hint=excluded.account_hint, updated_at=excluded.updated_at",
                      (provider, token_enc, scopes, account_hint, _now()))

    def get(self, provider: str) -> dict | None:
        with self.db.session() as c:
            r = c.execute("SELECT * FROM oauth_tokens WHERE provider=?", (provider,)).fetchone()
        return dict(r) if r else None

    def delete(self, provider: str) -> bool:
        with self.db.session() as c:
            return c.execute("DELETE FROM oauth_tokens WHERE provider=?", (provider,)).rowcount > 0


class VideoRepository:
    """Persistence for user-managed uploads and scheduled YouTube publications."""
    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _row(r) -> dict | None:
        if not r:
            return None
        d = dict(r)
        d["tags"] = json.loads(d.pop("tags_json") or "[]")
        return d

    def create(self, *, original_name, title, description, tags, content_type, size_bytes,
               object_key, thumbnail_key=None, visibility="private") -> dict:
        vid = _new_id()
        now = _now()
        with self.db.session() as c:
            c.execute("""INSERT INTO managed_videos
                (id,original_name,title,description,tags_json,content_type,size_bytes,object_key,thumbnail_key,
                 visibility,status,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?, 'uploaded',?,?)""",
                (vid, original_name, title, description, json.dumps(tags), content_type, size_bytes,
                 object_key, thumbnail_key, visibility, now, now))
        return self.get(vid)

    def get(self, video_id: str) -> dict | None:
        with self.db.session() as c:
            row = c.execute("SELECT * FROM managed_videos WHERE id=?", (video_id,)).fetchone()
        return self._row(row)

    def list(self, limit: int = 200) -> list[dict]:
        with self.db.session() as c:
            rows = c.execute("SELECT * FROM managed_videos ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r) for r in rows]

    def update(self, video_id: str, **fields) -> dict | None:
        allowed = {"title", "description", "tags", "thumbnail_key", "visibility", "status",
                   "scheduled_at", "youtube_video_id", "youtube_url", "error_message", "published_at"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get(video_id)
        if "tags" in updates:
            updates["tags_json"] = json.dumps(updates.pop("tags"))
        updates["updated_at"] = _now()
        clause = ",".join(f"{k}=?" for k in updates)
        with self.db.session() as c:
            c.execute(f"UPDATE managed_videos SET {clause} WHERE id=?", (*updates.values(), video_id))
        return self.get(video_id)

    def delete(self, video_id: str) -> bool:
        with self.db.session() as c:
            return c.execute("DELETE FROM managed_videos WHERE id=?", (video_id,)).rowcount > 0

    def due_or_scheduled(self) -> list[dict]:
        with self.db.session() as c:
            rows = c.execute("SELECT * FROM managed_videos WHERE status='scheduled' AND scheduled_at IS NOT NULL").fetchall()
        return [self._row(r) for r in rows]

    def recover_interrupted_uploads(self) -> int:
        """Mark uploads interrupted by a process crash so the owner can safely retry them."""
        with self.db.session() as c:
            cur = c.execute("UPDATE managed_videos SET status='failed', error_message=?, updated_at=? WHERE status='uploading'",
                            ("The backend stopped during publication. Review the video and schedule it again.", _now()))
            return cur.rowcount
