import threading
import faiss
from embeddings import embedder
from chunking import chunk_transcript
from transcript import get_transcript
from cache import video_cache, save_to_disk, load_from_disk, get_cache_key


class _InFlightBuild:
    """Single-flight coordination state for one in-progress index build."""

    def __init__(self):
        self.event = threading.Event()
        self.result = None
        self.error = None
        self.exception = None


_inflight: dict[str, _InFlightBuild] = {}
_registry_lock = threading.Lock()


def build_index_for_video(video_id):
    transcript, error = get_transcript(video_id)
    if transcript is None:
        return None, error
    chunks = chunk_transcript(transcript)
    if not chunks:
        return None, "This video's transcript is empty."
    embeddings = embedder.encode([c["text"] for c in chunks], convert_to_numpy=True, normalize_embeddings=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return (chunks, index), None


def get_or_build_index(video_id):
    cache_key = get_cache_key(video_id)

    # Fast path: in-memory cache hit
    cached = video_cache.get(cache_key)
    if cached is not None:
        return cached, None

    # Coordinate concurrent misses per cache_key without holding _registry_lock during I/O or encoding.
    with _registry_lock:
        cached = video_cache.get(cache_key)
        if cached is not None:
            return cached, None

        call = _inflight.get(cache_key)
        if call is None:
            call = _InFlightBuild()
            _inflight[cache_key] = call
            is_owner = True
        else:
            is_owner = False

    if not is_owner:
        call.event.wait()
        if call.exception is not None:
            raise call.exception
        return call.result, call.error

    try:
        disk_result = load_from_disk(video_id)
        if disk_result:
            video_cache[cache_key] = disk_result
            call.result = disk_result
            return disk_result, None

        result, error = build_index_for_video(video_id)
        if result is None:
            call.result = None
            call.error = error
            return None, error

        chunks, index = result
        save_to_disk(video_id, chunks, index)
        video_cache[cache_key] = (chunks, index)
        call.result = (chunks, index)
        return (chunks, index), None
    except BaseException as exc:
        call.exception = exc
        raise
    finally:
        with _registry_lock:
            if _inflight.get(cache_key) is call:
                _inflight.pop(cache_key, None)
        call.event.set()
