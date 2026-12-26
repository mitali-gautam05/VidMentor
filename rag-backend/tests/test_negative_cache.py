import threading
import time
import faiss
import numpy as np
import pytest
from youtube_transcript_api._errors import (
    IpBlocked,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
)

import cache
import indexer
import transcript


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    cache.video_cache.clear()
    cache.negative_cache.clear()
    indexer._inflight.clear()
    monkeypatch.setattr(cache, "CACHE_BACKEND", "disk")
    monkeypatch.setattr(cache, "CACHE_DIR", str(tmp_path))
    yield
    cache.video_cache.clear()
    cache.negative_cache.clear()
    indexer._inflight.clear()


@pytest.mark.parametrize(
    "exc_factory,expected_msg",
    [
        (lambda vid: TranscriptsDisabled(vid), "Captions are disabled for this video."),
        (lambda vid: NoTranscriptFound(vid, ["en"], None), "No transcript available in any language for this video."),
        (lambda vid: VideoUnavailable(vid), "Video not found or unavailable."),
    ],
)
def test_permanent_failures_are_negatively_cached(monkeypatch, exc_factory, expected_msg):
    video_id = "neg_perm_01"
    calls = {"count": 0}

    class FakeAPI:
        def fetch(self, vid, languages):
            calls["count"] += 1
            raise exc_factory(vid)

        def list(self, vid):
            return iter([])

    monkeypatch.setattr(transcript, "YouTubeTranscriptApi", lambda: FakeAPI())

    res1, err1 = indexer.get_or_build_index(video_id)
    assert res1 is None
    assert err1 == expected_msg
    assert calls["count"] == 1

    # Second request within TTL must hit negative cache without contacting YouTubeTranscriptApi
    res2, err2 = indexer.get_or_build_index(video_id)
    assert res2 is None
    assert err2 == expected_msg
    assert calls["count"] == 1


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda vid: RuntimeError("Connection timed out"),
        lambda vid: RequestBlocked(vid),
        lambda vid: IpBlocked(vid),
    ],
)
def test_transient_failures_and_rate_limits_are_not_cached(monkeypatch, exc_factory):
    video_id = "neg_trns_01"
    calls = {"count": 0}

    class FlakyAPI:
        def fetch(self, vid, languages):
            calls["count"] += 1
            raise exc_factory(vid)

    monkeypatch.setattr(transcript, "YouTubeTranscriptApi", lambda: FlakyAPI())

    res1, err1 = indexer.get_or_build_index(video_id)
    assert res1 is None
    assert err1 is not None
    assert calls["count"] == 1

    # Subsequent request must retry rather than serving a cached failure
    res2, err2 = indexer.get_or_build_index(video_id)
    assert res2 is None
    assert err2 is not None
    assert calls["count"] == 2
    assert len(cache.negative_cache) == 0


def test_negative_cache_ttl_expiration_triggers_fresh_attempt(monkeypatch):
    video_id = "neg_ttl_001"
    now = {"t": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: now["t"])
    monkeypatch.setattr(cache, "negative_cache", cache.NegativeCache(max_size=10, ttl_sec=30.0))

    calls = {"count": 0}

    class FakeAPI:
        def fetch(self, vid, languages):
            calls["count"] += 1
            raise TranscriptsDisabled(vid)

    monkeypatch.setattr(transcript, "YouTubeTranscriptApi", lambda: FakeAPI())

    res1, _ = indexer.get_or_build_index(video_id)
    assert res1 is None and calls["count"] == 1

    # Before expiry: cached
    now["t"] += 20.0
    res2, _ = indexer.get_or_build_index(video_id)
    assert res2 is None and calls["count"] == 1

    # After TTL expires: fresh attempt
    now["t"] += 15.0
    res3, _ = indexer.get_or_build_index(video_id)
    assert res3 is None and calls["count"] == 2


def test_negative_cache_capacity_and_lru_eviction(monkeypatch):
    now = {"t": 100.0}
    monkeypatch.setattr(time, "monotonic", lambda: now["t"])
    neg = cache.NegativeCache(max_size=2, ttl_sec=60.0)

    neg.set("k1", "err1")
    neg.set("k2", "err2")
    # Touch k1 so k2 becomes least-recently-used
    assert neg.get("k1") == "err1"
    neg.set("k3", "err3")

    assert len(neg) == 2
    assert neg.get("k1") == "err1"
    assert neg.get("k2") is None
    assert neg.get("k3") == "err3"


def test_successful_indexing_supersedes_stale_negative_entry(monkeypatch):
    video_id = "neg_supr_01"
    cache_key = cache.get_cache_key(video_id)
    cache.negative_cache.set(cache_key, "Old stale failure", ttl_sec=300.0)

    # Simulate positive disk cache entry or direct in-memory cache superseding negative entry
    chunks = [{"text": "Recovered video", "start": 0}]
    index = faiss.IndexFlatIP(4)
    index.add(np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32"))
    cache.video_cache[cache_key] = (chunks, index)

    res, err = indexer.get_or_build_index(video_id)
    assert err is None
    assert res[0] == chunks

    # Also test clearing negative entry on fresh build after expiry
    cache.video_cache.clear()
    cache.negative_cache.set(cache_key, "Old stale failure", ttl_sec=0.01)
    time.sleep(0.02)
    monkeypatch.setattr(indexer, "build_index_for_video", lambda vid: ((chunks, index), None))
    res2, err2 = indexer.get_or_build_index(video_id)
    assert err2 is None
    assert res2[0] == chunks
    assert cache.negative_cache.get(cache_key) is None


def test_negative_cache_with_single_flight_and_concurrency(monkeypatch):
    video_id = "neg_sf_0001"
    calls = {"count": 0}
    call_lock = threading.Lock()
    started = threading.Event()
    release = threading.Event()

    class SlowDisabledAPI:
        def fetch(self, vid, languages):
            with call_lock:
                calls["count"] += 1
            started.set()
            assert release.wait(timeout=5.0)
            raise TranscriptsDisabled(vid)

    monkeypatch.setattr(transcript, "YouTubeTranscriptApi", lambda: SlowDisabledAPI())

    results = [None] * 10

    def worker(idx):
        results[idx] = indexer.get_or_build_index(video_id)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    threads[0].start()
    assert started.wait(timeout=5.0)
    for t in threads[1:]:
        t.start()

    time.sleep(0.05)
    release.set()

    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert calls["count"] == 1
    assert indexer._inflight == {}
    for res, err in results:
        assert res is None
        assert err == "Captions are disabled for this video."

    # Subsequent request hits negative cache without calling YouTubeTranscriptApi again
    res_after, err_after = indexer.get_or_build_index(video_id)
    assert res_after is None
    assert err_after == "Captions are disabled for this video."
    assert calls["count"] == 1
