"""Secure local filesystem storage for tenant-scoped document uploads."""

import contextlib
import hashlib
import os
import re
import secrets
import stat
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from fastapi import status

from app.core.errors import AppError

ALLOWED_STORAGE_EXTENSIONS = frozenset({"pdf", "docx", "txt", "md"})
_STORAGE_KEY_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/"
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\."
    r"(pdf|docx|txt|md)$"
)


@dataclass(frozen=True, slots=True)
class StoredFile:
    """Metadata produced after atomically persisting an uploaded document."""

    storage_key: str
    size_bytes: int
    content_hash: str


def build_storage_key(
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    file_extension: str,
) -> str:
    """Build a canonical relative storage key using UUIDs only (never user filenames)."""
    ext = file_extension.strip().lower().lstrip(".")
    if ext not in ALLOWED_STORAGE_EXTENSIONS:
        raise AppError(
            "Unsupported document file extension.",
            code="unsupported_file_type",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    key = f"{organization_id}/{document_id}.{ext}"
    if not _STORAGE_KEY_RE.fullmatch(key):
        raise AppError(
            "Invalid document storage key.",
            code="invalid_storage_key",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    return key


def _chmod_quietly(path: Path, mode: int) -> None:
    with contextlib.suppress(OSError, NotImplementedError):
        os.chmod(path, mode)


def _fsync_dir_quietly(directory: Path) -> None:
    """Flush directory entry updates to disk on filesystems supporting dir fsync."""
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(directory, dir_flags)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(dir_fd)
    finally:
        with contextlib.suppress(OSError):
            os.close(dir_fd)


class LocalDocumentStorage:
    """Tenant-isolated local filesystem storage with atomic writes and symlink defenses."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).expanduser().resolve()

    def _ensure_dir(self, path: Path) -> None:
        if path.is_symlink():
            raise AppError(
                "Document storage path violates containment policy.",
                code="storage_access_denied",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        _chmod_quietly(path, 0o700)

    def _assert_no_symlink_below_root(self, candidate: Path) -> None:
        """Reject any symlink component inside `self.root_dir`."""
        current = candidate
        while True:
            if current.is_symlink():
                raise AppError(
                    "Document storage path violates containment policy.",
                    code="storage_access_denied",
                    status_code=status.HTTP_403_FORBIDDEN,
                )
            if current == self.root_dir or current.parent == current:
                break
            current = current.parent

    def _resolve_key(
        self,
        storage_key: str,
        *,
        organization_id: uuid.UUID | None = None,
    ) -> Path:
        if (
            not storage_key
            or "\x00" in storage_key
            or "\\" in storage_key
            or not _STORAGE_KEY_RE.fullmatch(storage_key)
        ):
            raise AppError(
                "Invalid document storage key.",
                code="storage_access_denied",
                status_code=status.HTTP_403_FORBIDDEN,
            )

        if organization_id is not None:
            key_org_prefix = storage_key.split("/", 1)[0]
            if key_org_prefix != str(organization_id):
                raise AppError(
                    "Access to this stored document is denied.",
                    code="storage_access_denied",
                    status_code=status.HTTP_403_FORBIDDEN,
                )

        candidate = self.root_dir / storage_key
        self._assert_no_symlink_below_root(candidate)
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(self.root_dir) or resolved == self.root_dir:
            raise AppError(
                "Document storage path violates containment policy.",
                code="storage_access_denied",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        return resolved

    def path_for_key(
        self,
        storage_key: str,
        *,
        organization_id: uuid.UUID | None = None,
    ) -> Path:
        """Return the validated absolute path for a canonical storage key."""
        return self._resolve_key(storage_key, organization_id=organization_id)

    def save_stream(
        self,
        *,
        organization_id: uuid.UUID,
        document_id: uuid.UUID,
        file_extension: str,
        chunks: Iterable[bytes],
        max_bytes: int,
    ) -> StoredFile:
        """Atomically stream chunks to disk (`0600`) while hashing and enforcing `max_bytes`."""
        storage_key = build_storage_key(organization_id, document_id, file_extension)
        self._ensure_dir(self.root_dir)
        org_dir = self.root_dir / str(organization_id)
        self._ensure_dir(org_dir)

        final_path = self._resolve_key(storage_key, organization_id=organization_id)
        tmp_name = f".{document_id}.{secrets.token_hex(8)}.tmp"
        tmp_path = org_dir / tmp_name

        hasher = hashlib.sha256()
        total_bytes = 0
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd: int | None = None

        try:
            fd = os.open(tmp_path, flags, 0o600)
            with os.fdopen(fd, "wb") as handle:
                fd = None  # Owned by file object now.
                for chunk in chunks:
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise AppError(
                            "Uploaded file exceeds the maximum allowed size.",
                            code="file_too_large",
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        )
                    hasher.update(chunk)
                    handle.write(chunk)
                if total_bytes == 0:
                    raise AppError(
                        "Uploaded file is empty.",
                        code="empty_file",
                        status_code=status.HTTP_400_BAD_REQUEST,
                    )
                handle.flush()
                os.fsync(handle.fileno())

            _chmod_quietly(tmp_path, 0o600)
            self._assert_no_symlink_below_root(final_path)
            os.replace(tmp_path, final_path)
            _chmod_quietly(final_path, 0o600)
            _fsync_dir_quietly(org_dir)
        except Exception:
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise

        return StoredFile(
            storage_key=storage_key,
            size_bytes=total_bytes,
            content_hash=hasher.hexdigest(),
        )

    def save_bytes(
        self,
        *,
        organization_id: uuid.UUID,
        document_id: uuid.UUID,
        file_extension: str,
        data: bytes,
        max_bytes: int | None = None,
    ) -> StoredFile:
        """Atomically persist an in-memory validated payload."""
        effective_max = len(data) if max_bytes is None else max_bytes
        return self.save_stream(
            organization_id=organization_id,
            document_id=document_id,
            file_extension=file_extension,
            chunks=(data,),
            max_bytes=max(1, effective_max),
        )

    def open_read_handle(
        self,
        storage_key: str,
        *,
        organization_id: uuid.UUID | None = None,
    ) -> tuple[BinaryIO, int]:
        """Safely open a regular stored file with `O_NOFOLLOW` and return `(handle, size_bytes)`.

        Eliminates path-stat/open TOCTOU races by inspecting `os.fstat` on the opened FD.
        Caller owns closing the returned file object.
        """
        path = self._resolve_key(storage_key, organization_id=organization_id)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
        except FileNotFoundError as exc:
            raise AppError(
                "Stored document file was not found.",
                code="document_file_missing",
                status_code=status.HTTP_404_NOT_FOUND,
            ) from exc
        except OSError as exc:
            raise AppError(
                "Unable to access stored document file.",
                code="storage_access_denied",
                status_code=status.HTTP_403_FORBIDDEN,
            ) from exc

        try:
            handle = os.fdopen(fd, "rb")
        except OSError as exc:
            with contextlib.suppress(OSError):
                os.close(fd)
            raise AppError(
                "Unable to access stored document file.",
                code="storage_access_denied",
                status_code=status.HTTP_403_FORBIDDEN,
            ) from exc

        try:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode):
                handle.close()
                raise AppError(
                    "Stored document path is not a regular file.",
                    code="storage_access_denied",
                    status_code=status.HTTP_403_FORBIDDEN,
                )
            return handle, int(st.st_size)
        except AppError:
            raise
        except OSError as exc:
            with contextlib.suppress(OSError):
                handle.close()
            raise AppError(
                "Unable to inspect stored document file.",
                code="storage_read_error",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

    def read_bytes(
        self,
        storage_key: str,
        *,
        organization_id: uuid.UUID | None = None,
        max_bytes: int | None = None,
    ) -> bytes:
        """Safely read a stored document without following symlinks."""
        handle, _size_bytes = self.open_read_handle(
            storage_key,
            organization_id=organization_id,
        )
        try:
            with handle:
                if max_bytes is not None:
                    data = handle.read(max_bytes + 1)
                    if len(data) > max_bytes:
                        raise AppError(
                            "Stored document exceeds the maximum allowed size.",
                            code="file_too_large",
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        )
                    return data
                return handle.read()
        except AppError:
            raise
        except OSError as exc:
            raise AppError(
                "Unable to read stored document file.",
                code="storage_read_error",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

    def delete(
        self,
        storage_key: str,
        *,
        organization_id: uuid.UUID | None = None,
    ) -> bool:
        """Safely delete a stored document without following symlinks.

        Returns True if a file was deleted, False if it was already absent.
        """
        path = self._resolve_key(storage_key, organization_id=organization_id)
        try:
            path.unlink()
            if path.parent != self.root_dir:
                with contextlib.suppress(OSError):
                    path.parent.rmdir()
                    _fsync_dir_quietly(self.root_dir)
            _fsync_dir_quietly(path.parent)
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise AppError(
                "Unable to delete stored document file.",
                code="storage_delete_error",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

    def iter_stored_keys(self) -> Iterable[tuple[str, float]]:
        """Yield `(storage_key, mtime_epoch)` for non-symlink canonical files on disk."""
        if not self.root_dir.exists() or self.root_dir.is_symlink():
            return
        for org_dir in sorted(self.root_dir.iterdir()):
            if org_dir.is_symlink() or not org_dir.is_dir():
                continue
            for entry in sorted(org_dir.iterdir()):
                if entry.is_symlink() or not entry.is_file():
                    continue
                if entry.name.startswith("."):
                    continue
                key = f"{org_dir.name}/{entry.name}"
                if not _STORAGE_KEY_RE.fullmatch(key):
                    continue
                with contextlib.suppress(OSError):
                    yield key, entry.stat(follow_symlinks=False).st_mtime

    def iter_temp_files(self) -> Iterable[tuple[Path, float]]:
        """Yield `(absolute_path, mtime_epoch)` for leftover hidden `.tmp` upload files."""
        if not self.root_dir.exists() or self.root_dir.is_symlink():
            return
        for org_dir in sorted(self.root_dir.iterdir()):
            if org_dir.is_symlink() or not org_dir.is_dir():
                continue
            for entry in sorted(org_dir.iterdir()):
                if entry.is_symlink() or not entry.is_file():
                    continue
                if not (entry.name.startswith(".") and entry.name.endswith(".tmp")):
                    continue
                with contextlib.suppress(OSError):
                    yield entry, entry.stat(follow_symlinks=False).st_mtime

    def iter_org_dirs(self) -> Iterable[tuple[Path, str, float]]:
        """Yield `(org_dir_path, org_dir_name, mtime_epoch)` for non-symlink subdirectories."""
        if not self.root_dir.exists() or self.root_dir.is_symlink():
            return
        for entry in sorted(self.root_dir.iterdir()):
            if entry.is_symlink() or not entry.is_dir():
                continue
            with contextlib.suppress(OSError):
                yield entry, entry.name, entry.stat(follow_symlinks=False).st_mtime

    def count_suspicious_entries(self) -> int:
        """Count symlinks or non-canonical entries under storage root (never deletes them)."""
        if not self.root_dir.exists():
            return 0
        if self.root_dir.is_symlink():
            return 1
        uuid_re = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
        suspicious = 0
        for top in self.root_dir.iterdir():
            if top.is_symlink() or not top.is_dir() or not uuid_re.fullmatch(top.name):
                suspicious += 1
                continue
            for entry in top.iterdir():
                if entry.is_symlink() or not entry.is_file():
                    suspicious += 1
                    continue
                if entry.name.startswith(".") and entry.name.endswith(".tmp"):
                    continue
                if not _STORAGE_KEY_RE.fullmatch(f"{top.name}/{entry.name}"):
                    suspicious += 1
        return suspicious
