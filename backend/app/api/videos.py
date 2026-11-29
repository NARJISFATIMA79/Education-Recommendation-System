from __future__ import annotations

import json
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from ..container import Container
from ..schemas.api import VideoScheduleRequest, VideoUpdateRequest
from ..services.youtube.video_platform import VideoPlatformError
from .deps import get_container, not_found

router = APIRouter(prefix="/api/videos", tags=["video management"])


def _raise(exc: VideoPlatformError):
    message = str(exc)
    code = "video_platform_error"
    status = 422
    if "not found" in message.lower():
        code, status = "not_found", 404
    elif "not configured" in message.lower():
        code, status = "storage_not_configured", 503
    elif "google" in message.lower() or "youtube" in message.lower():
        code, status = "youtube_authorization_required", 409
    raise HTTPException(status_code=status, detail={"error": {"code": code, "message": message}}) from exc


@router.get("")
def list_videos(c: Container = Depends(get_container)):
    return c.video_platform.list()


@router.post("")
def upload_video(file: UploadFile = File(...), title: str = Form(...), description: str = Form(""),
                       tags: str = Form("[]"), visibility: str = Form("private"),
                       thumbnail: UploadFile | None = File(None), c: Container = Depends(get_container)):
    if not file.filename:
        raise HTTPException(400, "Choose a video file.")
    if not title.strip():
        raise HTTPException(422, "Video title cannot be empty.")
    content_type = file.content_type or "application/octet-stream"
    if not content_type.startswith("video/"):
        raise HTTPException(415, "The selected file must be a video.")
    size = file.size
    if size is None:
        file.file.seek(0, 2)
        size = file.file.tell()
        file.file.seek(0)
    if size > c.settings.max_video_upload_bytes:
        raise HTTPException(413, f"Video exceeds the {c.settings.max_video_upload_mb} MB limit.")
    try:
        parsed_tags = json.loads(tags or "[]")
        if not isinstance(parsed_tags, list) or not all(isinstance(x, str) for x in parsed_tags):
            raise ValueError
    except ValueError as exc:
        raise HTTPException(422, "Tags must be a JSON array of strings.") from exc
    if thumbnail and thumbnail.filename and (thumbnail.content_type or "") not in {"image/jpeg", "image/png"}:
        raise HTTPException(415, "Thumbnail must be a JPEG or PNG image.")
    try:
        return c.video_platform.upload(file.file, file.filename, content_type, size, title, description,
            parsed_tags, visibility, thumbnail.file if thumbnail and thumbnail.filename else None,
            thumbnail.filename if thumbnail else None)
    except VideoPlatformError as exc:
        _raise(exc)


@router.get("/{video_id}")
def get_video(video_id: str, c: Container = Depends(get_container)):
    row = c.videos.get(video_id)
    if not row:
        raise not_found("Video")
    return c.video_platform.public_row(row)


@router.patch("/{video_id}")
def update_video(video_id: str, req: VideoUpdateRequest, c: Container = Depends(get_container)):
    try:
        fields = req.model_dump(exclude_unset=True)
        return c.video_platform.update(video_id, **fields)
    except VideoPlatformError as exc:
        _raise(exc)


@router.post("/{video_id}/schedule")
def schedule_video(video_id: str, req: VideoScheduleRequest, c: Container = Depends(get_container)):
    try:
        return c.video_platform.schedule(video_id, req.scheduled_at, req.visibility)
    except VideoPlatformError as exc:
        _raise(exc)


@router.post("/{video_id}/unschedule")
def unschedule_video(video_id: str, c: Container = Depends(get_container)):
    try:
        return c.video_platform.unschedule(video_id)
    except VideoPlatformError as exc:
        _raise(exc)


@router.delete("/{video_id}")
def delete_video(video_id: str, c: Container = Depends(get_container)):
    try:
        if not c.video_platform.delete(video_id):
            raise not_found("Video")
        return {"deleted": True}
    except VideoPlatformError as exc:
        _raise(exc)

