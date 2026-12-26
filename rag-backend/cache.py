import os
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict
import faiss
import re
import numpy as np
from config import (
    CACHE_DIR, CACHE_BACKEND, REDIS_URL, CACHE_TTL_SEC,
    EMBEDDING_MODEL, WINDOW_SEC, OVERLAP_SEC,
)

logger = logging.getLogger(__name__)

# Prefix for every Redis key, so VidMentor never touches other keys on a shared Redis.
REDIS_KEY_PREFIX = "vidmentor:cache:v1:"

# After a Redis failure, skip Redis for this many seconds so requests don't each wait on the timeout.
REDIS_BACKOFF_SEC = 30

# Maximum allowed modification time difference between .index and _chunks.json.
# Files written together have identical timestamps; drift indicates an interrupted write.
MAX_PAIR_DRIFT_SEC = 5.0

# Bounded retry parameters for Windows sharing violations during atomic replace.
MAX_REPLACE_RETRIES = 15
INITIAL_REPLACE_DELAY_SEC = 0.01
MAX_REPLACE_DELAY_SEC = 0.05

# In-memory cache: cache_key -> (chunks, index)
video_cache = {}

# Bounded in-memory negative cache defaults
NEGATIVE_CACHE_TTL_SEC = 300.0
NEGATIVE_CACHE_MAX_SIZE = 256


class NegativeCache:
    """Thread-safe, TTL- and capacity-bounded LRU negative cache for permanent failures."""

    def __init__(
        self,
        max_size: int = NEGATIVE_CACHE_MAX_SIZE,
        ttl_sec: float = NEGATIVE_CACHE_TTL_SEC,
    ):
        self._max_size = max(1, int(max_size))
        self._ttl_sec = max(0.0, float(ttl_sec))
        self._entries: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._lock = threading.Lock()

    def _purge_expired_locked(self, now: float) -> None:
        expired = [k for k, (_, expires_at) in self._entries.items() if now >= expires_at]
        for k in expired:
            del self._entries[k]

    def get(self, key: str) -> str | None:
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            error, expires_at = entry
            if now >= expires_at:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return error

    def set(self, key: str, error: str, ttl_sec: float | None = None) -> None:
        ttl = self._ttl_sec if ttl_sec is None else max(0.0, float(ttl_sec))
        if ttl <= 0:
            return
        now = time.monotonic()
        expires_at = now + ttl
        with self._lock:
            self._purge_expired_locked(now)
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = (str(error), expires_at)
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)

    def clear_key(self, key: str) -> None:
        with self._lock:
            self._entries.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            self._purge_expired_locked(time.monotonic())
            return len(self._entries)


negative_cache = NegativeCache()

# YouTube ID pattern: 11 characters from A-Z, a-z, 0-9, _, -
VIDEO_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{11}")


def _validate_video_id(video_id: str) -> str:
    """Validate video_id format and reject path traversal attempts."""
    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise ValueError("Invalid video_id format. Must be 11 characters from A-Z, a-z, 0-9, _, -")
    return video_id


def get_cache_key(video_id: str, model_name: str | None = None) -> str:
    _validate_video_id(video_id)
    if model_name is None:
        model_name = EMBEDDING_MODEL
    safe_model = str(model_name).replace("/", "_").replace("\\", "_")
    # Chunk settings are part of the key, so changing them rebuilds the index
    # instead of reusing chunks made with the old settings.
    return f"{video_id}_{safe_model}_w{WINDOW_SEC}_o{OVERLAP_SEC}"


def _valid_chunks(chunks):
    if not isinstance(chunks, list):
        return False
    return all(isinstance(c, dict) and "text" in c and "start" in c for c in chunks)


def _cleanup_file(path: str) -> None:
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _purge_cache_pair(idx_path: str, chunks_path: str) -> None:
    """Remove an invalid, corrupted, or mismatched cache pair."""
    _cleanup_file(idx_path)
    _cleanup_file(chunks_path)


def cleanup_stale_tmp_files(cache_dir: str | None = None, stale_age_sec: float = 300.0) -> int:
    """Remove orphaned temporary files left behind by crashed or killed processes.

    Files in cache_dir matching '*.tmp.*' or ending with '.tmp' older than
    stale_age_sec (default 300s) are deleted. If stale_age_sec is 0, all temporary
    files are removed immediately.
    """
    target_dir = cache_dir if cache_dir is not None else CACHE_DIR
    if not os.path.isdir(target_dir):
        return 0

    now = time.time()
    cleaned = 0
    try:
        for entry in os.scandir(target_dir):
            if entry.is_file() and (".tmp." in entry.name or entry.name.endswith(".tmp")):
                try:
                    mtime = entry.stat().st_mtime
                    if (now - mtime) >= stale_age_sec:
                        os.remove(entry.path)
                        cleaned += 1
                except OSError:
                    pass
    except OSError:
        pass
    return cleaned


def _is_windows_sharing_violation(exc: BaseException) -> bool:
    return (
        isinstance(exc, PermissionError)
        or getattr(exc, "winerror", None) in (5, 32)
        or "Permission denied" in str(exc)
    )


def _atomic_replace(
    src: str,
    dst: str,
    retries: int = MAX_REPLACE_RETRIES,
    delay: float = INITIAL_REPLACE_DELAY_SEC,
) -> None:
    """Atomically replace dst with src, retrying briefly on Windows sharing violations.

    Bounded with a strictly clamped maximum retry count and capped delay to prevent hangs.
    """
    max_attempts = max(1, min(retries, 30))
    current_delay = delay
    for attempt in range(max_attempts):
        try:
            os.replace(src, dst)
            return
        except (PermissionError, OSError) as e:
            if not _is_windows_sharing_violation(e) or attempt == max_attempts - 1:
                raise
            time.sleep(current_delay)
            current_delay = min(current_delay * 1.5, MAX_REPLACE_DELAY_SEC)


class DiskStore:
    """Cache on local disk (or a mounted persistent volume). Reads cache.CACHE_DIR on every call."""

    def save(self, key, chunks, index):
        os.makedirs(CACHE_DIR, exist_ok=True)
        idx_path = os.path.join(CACHE_DIR, f"{key}.index")
        chunks_path = os.path.join(CACHE_DIR, f"{key}_chunks.json")

        # Stage to unique temporary files in CACHE_DIR so os.replace stays on the same filesystem.
        tmp_chunks = f"{chunks_path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
        tmp_idx = f"{idx_path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"

        try:
            with open(tmp_chunks, "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())

            faiss.write_index(index, tmp_idx)
            with open(tmp_idx, "a+b") as f:
                f.flush()
                os.fsync(f.fileno())

            # Synchronize modification timestamps so load() can detect interrupted two-phase writes.
            write_time = time.time()
            os.utime(tmp_idx, (write_time, write_time))
            os.utime(tmp_chunks, (write_time, write_time))

            _atomic_replace(tmp_idx, idx_path)
            _atomic_replace(tmp_chunks, chunks_path)
        except Exception as e:
            _cleanup_file(tmp_chunks)
            _cleanup_file(tmp_idx)
            logger.error("Failed to save disk cache for %s: %s", key, e)
            raise

    def load(self, key, retries: int = 5, retry_delay: float = 0.005):
        idx_path = os.path.join(CACHE_DIR, f"{key}.index")
        chunks_path = os.path.join(CACHE_DIR, f"{key}_chunks.json")

        max_attempts = max(1, min(retries, 10))
        for attempt in range(max_attempts):
            idx_exists = os.path.exists(idx_path)
            chunks_exists = os.path.exists(chunks_path)

            # Cold-cache miss: return immediately without sleeping when neither file exists.
            if not idx_exists and not chunks_exists:
                return None

            # Exactly one file exists: a two-phase replacement may be in progress.
            if not (idx_exists and chunks_exists):
                if attempt < max_attempts - 1:
                    time.sleep(retry_delay)
                    continue
                return None

            try:
                mtime_idx = os.path.getmtime(idx_path)
                mtime_chunks = os.path.getmtime(chunks_path)
                if abs(mtime_idx - mtime_chunks) > MAX_PAIR_DRIFT_SEC:
                    if attempt < max_attempts - 1:
                        time.sleep(retry_delay)
                        continue
                    logger.warning(
                        "Cache files for %s have mismatched timestamps (drift=%.2fs), purging stale pair",
                        key,
                        abs(mtime_idx - mtime_chunks),
                    )
                    _purge_cache_pair(idx_path, chunks_path)
                    return None

                with open(chunks_path, "r", encoding="utf-8") as f:
                    chunks = json.load(f)

                if not _valid_chunks(chunks):
                    logger.warning("Cache chunks for %s failed validation, purging pair", key)
                    _purge_cache_pair(idx_path, chunks_path)
                    return None

                index = faiss.read_index(idx_path)
                if index.ntotal != len(chunks):
                    if attempt < max_attempts - 1:
                        time.sleep(retry_delay)
                        continue
                    logger.warning(
                        "Cache files for %s have mismatched counts (index.ntotal=%d, len(chunks)=%d), purging pair",
                        key,
                        index.ntotal,
                        len(chunks),
                    )
                    _purge_cache_pair(idx_path, chunks_path)
                    return None

                return chunks, index
            except (PermissionError, OSError, RuntimeError) as e:
                if _is_windows_sharing_violation(e) and attempt < max_attempts - 1:
                    time.sleep(retry_delay)
                    continue
                if isinstance(e, RuntimeError) and not _is_windows_sharing_violation(e):
                    logger.warning("Corrupt FAISS index for %s (%s), purging pair", key, e)
                    _purge_cache_pair(idx_path, chunks_path)
                    return None
                logger.warning("Failed to load disk cache for %s, treating as miss: %s", key, e)
                return None
            except (json.JSONDecodeError, ValueError) as e:
                logger.warning("Corrupt disk cache for %s (%s), purging pair", key, e)
                _purge_cache_pair(idx_path, chunks_path)
                return None

        return None


class RedisStore:
    """Cache in Redis. Any Redis problem is logged and treated as a miss; nothing is raised."""

    def __init__(self, client=None, url=None, ttl=None):
        self._client = client
        self._url = url if url is not None else REDIS_URL
        self.ttl = CACHE_TTL_SEC if ttl is None else ttl
        self._down_until = 0.0

    def _in_backoff(self):
        return time.monotonic() < self._down_until

    def _mark_down(self):
        self._down_until = time.monotonic() + REDIS_BACKOFF_SEC

    def _get_client(self):
        if self._client is None:
            try:
                import redis  # imported only when the Redis backend is used
                self._client = redis.Redis.from_url(
                    self._url, socket_connect_timeout=2, socket_timeout=2
                )
            except Exception as e:
                logger.warning("Redis cache unavailable, treating as miss: %s", e)
                return None
        return self._client

    @staticmethod
    def _keys(key):
        return f"{REDIS_KEY_PREFIX}{key}:index", f"{REDIS_KEY_PREFIX}{key}:chunks"

    def save(self, key, chunks, index):
        if self._in_backoff():
            return
        try:
            client = self._get_client()
            if client is None:
                return
            index_key, chunks_key = self._keys(key)
            index_bytes = faiss.serialize_index(index).tobytes()
            chunks_bytes = json.dumps(chunks, ensure_ascii=False).encode("utf-8")
            ex = self.ttl if self.ttl and self.ttl > 0 else None
            # One transaction so a reader never sees the chunks without the index.
            pipe = client.pipeline(transaction=True)
            pipe.set(index_key, index_bytes, ex=ex)
            pipe.set(chunks_key, chunks_bytes, ex=ex)
            pipe.execute()
        except Exception as e:
            self._mark_down()
            logger.warning("Redis cache save failed for %s: %s", key, e)

    def load(self, key):
        if self._in_backoff():
            return None
        # Only the Redis calls start the backoff. A bad entry is a miss for that video only.
        try:
            client = self._get_client()
            if client is None:
                return None
            index_key, chunks_key = self._keys(key)
            chunks_raw = client.get(chunks_key)
            index_raw = client.get(index_key)
        except Exception as e:
            self._mark_down()
            logger.warning("Redis cache load failed for %s: %s", key, e)
            return None
        if chunks_raw is None or index_raw is None:
            return None
        try:
            chunks = json.loads(chunks_raw)
            if not _valid_chunks(chunks):
                logger.warning("Redis cache entry for %s has invalid chunks, ignoring", key)
                return None
            index = faiss.deserialize_index(np.frombuffer(index_raw, dtype="uint8"))
        except Exception as e:
            logger.warning("Redis cache entry for %s is corrupt, ignoring: %s", key, e)
            return None
        return chunks, index


_redis_store = None
_warned_backends = set()


def get_store():
    """Return the store chosen by CACHE_BACKEND (disk unless set to redis)."""
    global _redis_store
    if CACHE_BACKEND not in ("disk", "redis") and CACHE_BACKEND not in _warned_backends:
        _warned_backends.add(CACHE_BACKEND)
        logger.warning("Unknown CACHE_BACKEND %r, falling back to disk (use 'disk' or 'redis')", CACHE_BACKEND)
    if CACHE_BACKEND == "redis":
        if _redis_store is None:
            _redis_store = RedisStore()
        return _redis_store
    return DiskStore()


if CACHE_BACKEND == "disk":
    os.makedirs(CACHE_DIR, exist_ok=True)
    cleanup_stale_tmp_files()


# Kept under the old names so indexer.py and existing callers keep working.
def save_to_disk(video_id, chunks, index, model_name=None):
    get_store().save(get_cache_key(video_id, model_name), chunks, index)


def load_from_disk(video_id, model_name=None):
    return get_store().load(get_cache_key(video_id, model_name))
