"""Authenticated browser-to-host attachment staging for Hermes Webapp."""

from __future__ import annotations

import asyncio
import os

import re
import secrets
from pathlib import Path
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from hermes_constants import WEBAPP_ATTACHMENT_MAX_BYTES
from hermes_cli.staged_uploads import (
    _SAFE_FILENAME,
    _STAGED_PREFIX,
    _UPLOADS_DIR,
    _prune_stale_uploads,
    _safe_filename,
    ensure_profile_subdir,
    publish_staged_upload,
    resolve_upload_home,
    staged_upload_descriptor,
)


router = APIRouter()
_MAX_UPLOAD_BYTES = WEBAPP_ATTACHMENT_MAX_BYTES
_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{24}$")
_PART_PREFIX = ".part-"


class ChunkInitRequest(BaseModel):
    filename: str = "attachment"
    size: int = 0
    profile: str | None = None


class ChunkCompleteRequest(BaseModel):
    upload_id: str
    filename: str = "attachment"
    profile: str | None = None


def _part_path(profile_home: Path, upload_id: str) -> Path:
    if not _UPLOAD_ID_RE.match(upload_id):
        raise HTTPException(status_code=400, detail="Invalid upload_id")
    upload_root = ensure_profile_subdir(
        profile_home,
        _UPLOADS_DIR,
        denied="Upload directory is not writable",
        failed="Could not create upload directory",
        mode=0o700,
    )
    return upload_root / f"{_PART_PREFIX}{upload_id}"


@router.post("/api/chat/file-upload/init")
async def init_chunked_chat_file(body: ChunkInitRequest):
    """Start a chunked upload session for large files (up to 3 GiB) so no single request hits proxy timeouts."""
    if body.size > _MAX_UPLOAD_BYTES:
        cap_gib = _MAX_UPLOAD_BYTES // (1024 * 1024 * 1024)
        raise HTTPException(status_code=413, detail=f"File is too large; cap is {cap_gib} GiB")
    profile_home = await asyncio.to_thread(resolve_upload_home, body.profile)
    upload_id = secrets.token_hex(12)

    def _create_part() -> None:
        part = _part_path(profile_home, upload_id)
        _prune_stale_uploads(part.parent)
        fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)

    await asyncio.to_thread(_create_part)
    return {"ok": True, "upload_id": upload_id}


@router.post("/api/chat/file-upload/chunk")
async def append_chunked_chat_file(
    upload_id: str = Form(...),
    offset: int = Form(...),
    profile: str | None = Form(None),
    chunk: UploadFile = File(...),
):
    """Append one chunk (<= 16 MiB) at the expected byte offset so retries are idempotent."""
    profile_home = await asyncio.to_thread(resolve_upload_home, profile)
    try:
        data = await chunk.read()
    finally:
        await chunk.close()

    def _write_chunk() -> int:
        part = _part_path(profile_home, upload_id)
        if not part.is_file():
            raise HTTPException(status_code=404, detail="Upload session not found")
        cur_size = part.stat().st_size
        if offset == cur_size - len(data) and len(data) > 0:
            # Idempotent retry of the immediately preceding chunk.
            return cur_size
        if offset != cur_size:
            raise HTTPException(
                status_code=409,
                detail=f"Chunk offset mismatch: expected {cur_size}, got {offset}",
            )
        if cur_size + len(data) > _MAX_UPLOAD_BYTES:
            part.unlink(missing_ok=True)
            cap_gib = _MAX_UPLOAD_BYTES // (1024 * 1024 * 1024)
            raise HTTPException(status_code=413, detail=f"File is too large; cap is {cap_gib} GiB")
        with part.open("ab") as handle:
            handle.write(data)
            handle.flush()
        return cur_size + len(data)

    received = await asyncio.to_thread(_write_chunk)
    return {"ok": True, "received": received}


@router.post("/api/chat/file-upload/complete")
async def complete_chunked_chat_file(body: ChunkCompleteRequest):
    """Finalize a chunked upload into a staged attachment under $HERMES_HOME/uploads."""
    profile_home = await asyncio.to_thread(resolve_upload_home, body.profile)

    def _finalize() -> tuple[Path, int]:
        part = _part_path(profile_home, body.upload_id)
        if not part.is_file():
            raise HTTPException(status_code=404, detail="Upload session not found")
        total = part.stat().st_size
        if total > _MAX_UPLOAD_BYTES:
            part.unlink(missing_ok=True)
            raise HTTPException(status_code=413, detail="File exceeds maximum upload size")
        target = part.parent / f"{_STAGED_PREFIX}{secrets.token_hex(8)}-{_safe_filename(body.filename)}"
        os.replace(part, target)
        os.chmod(target, 0o600)
        return target, total

    target, total = await asyncio.to_thread(_finalize)
    result = {"ok": True, "path": str(target), "size": total}
    if descriptor := await asyncio.to_thread(staged_upload_descriptor, target, profile_home):
        result["staged_upload"] = descriptor
    return result


@router.post("/api/chat/file-upload")
async def upload_chat_file(
    file: UploadFile = File(...),
    profile: str | None = None,
):
    """Stage one user-selected browser file under the active Hermes profile.

    The client never chooses a server path. A unique 0600 file under
    ``$HERMES_HOME/uploads`` is returned for the existing ``file.attach`` flow.
    """
    profile_home = await asyncio.to_thread(resolve_upload_home, profile)
    try:
        # FastAPI has already spooled the complete upload outside the profile.
        # Check the actual bytes, then publish that spool into the resolved home.
        total = await asyncio.to_thread(file.file.seek, 0, os.SEEK_END)
        if total > _MAX_UPLOAD_BYTES:
            cap_mib = _MAX_UPLOAD_BYTES // (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"File is too large; cap is {cap_mib} MiB",
            )
        target = await asyncio.to_thread(
            publish_staged_upload,
            file.file,
            profile_home,
            file.filename or "attachment",
        )
    finally:
        await file.close()

    result = {"ok": True, "path": str(target), "size": total}
    if descriptor := await asyncio.to_thread(staged_upload_descriptor, target, profile_home):
        result["staged_upload"] = descriptor
    return result
