import threading
import time
import faiss
import numpy as np
import pytest

import cache
import indexer


def _make_dummy_result(label="Hello world"):
    chunks = [{"text": label, "start": 0}]
    index = faiss.IndexFlatIP(4)
    index.add(np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32"))
    return chunks, index


@pytest.fixture(autouse=True)
def clean_indexer_state(tmp_path, monkeypatch):
    cache.video_cache.clear()
    indexer._inflight.clear()
    monkeypatch.setattr(cache, "CACHE_BACKEND", "disk")
    monkeypatch.setattr(cache, "CACHE_DIR", str(tmp_path))
    yield
    cache.video_cache.clear()
    indexer._inflight.clear()


def test_empty_transcript_returns_friendly_error(monkeypatch):
    monkeypatch.setattr(indexer, "get_transcript", lambda video_id: ([], None))
    result, error = indexer.build_index_for_video("abc12345678")
    assert result is None
    assert error


def test_single_flight_ten_concurrent_requests(monkeypatch):
    video_id = "sf_vid_0001"
    expected = _make_dummy_result("Single flight chunk")
    build_calls = []
    call_lock = threading.Lock()
    started = threading.Event()
    release = threading.Event()

    def slow_build(vid):
        with call_lock:
            build_calls.append(vid)
        started.set()
        assert release.wait(timeout=5.0)
        return expected, None

    monkeypatch.setattr(indexer, "build_index_for_video", slow_build)

    results = [None] * 10
    errors = []

    def worker(idx):
        try:
            results[idx] = indexer.get_or_build_index(video_id)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    threads[0].start()
    assert started.wait(timeout=5.0)
    for t in threads[1:]:
        t.start()

    # Give waiter threads a moment to block on the single-flight event before releasing
    time.sleep(0.05)
    release.set()

    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert not errors
    assert build_calls == [video_id]
    assert indexer._inflight == {}
    for res, err in results:
        assert err is None
        assert res[0] == expected[0]
        assert res[1].ntotal == 1


def test_different_videos_index_concurrently(monkeypatch):
    vid_a = "sf_vid_aaaa"
    vid_b = "sf_vid_bbbb"
    both_entered = threading.Barrier(2, timeout=5.0)

    def concurrent_build(vid):
        both_entered.wait()
        return _make_dummy_result(f"chunk-{vid}"), None

    monkeypatch.setattr(indexer, "build_index_for_video", concurrent_build)

    results = {}

    def worker(vid):
        results[vid] = indexer.get_or_build_index(vid)

    t1 = threading.Thread(target=worker, args=(vid_a,))
    t2 = threading.Thread(target=worker, args=(vid_b,))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert results[vid_a][1] is None and results[vid_a][0][0][0]["text"] == f"chunk-{vid_a}"
    assert results[vid_b][1] is None and results[vid_b][0][0][0]["text"] == f"chunk-{vid_b}"
    assert indexer._inflight == {}


def test_single_flight_cleans_up_on_failed_build(monkeypatch):
    video_id = "sf_fail_001"
    started = threading.Event()
    release = threading.Event()
    calls = []

    def failing_build(vid):
        calls.append(vid)
        started.set()
        assert release.wait(timeout=5.0)
        return None, "Captions are disabled for this video."

    monkeypatch.setattr(indexer, "build_index_for_video", failing_build)

    results = [None] * 4

    def worker(idx):
        results[idx] = indexer.get_or_build_index(video_id)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    threads[0].start()
    assert started.wait(timeout=5.0)
    for t in threads[1:]:
        t.start()

    time.sleep(0.05)
    release.set()

    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert len(calls) == 1
    assert indexer._inflight == {}
    for res, err in results:
        assert res is None
        assert err == "Captions are disabled for this video."


def test_single_flight_cleans_up_on_unexpected_exception(monkeypatch):
    video_id = "sf_excp_001"
    started = threading.Event()
    release = threading.Event()

    def crashing_build(vid):
        started.set()
        assert release.wait(timeout=5.0)
        raise RuntimeError("boom")

    monkeypatch.setattr(indexer, "build_index_for_video", crashing_build)

    caught = []

    def worker():
        try:
            indexer.get_or_build_index(video_id)
        except RuntimeError as exc:
            caught.append(str(exc))

    threads = [threading.Thread(target=worker) for _ in range(3)]
    threads[0].start()
    assert started.wait(timeout=5.0)
    for t in threads[1:]:
        t.start()

    time.sleep(0.05)
    release.set()

    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert caught == ["boom", "boom", "boom"]
    assert indexer._inflight == {}


def test_subsequent_request_retries_after_failed_build(monkeypatch):
    video_id = "sf_rtry_001"
    attempts = {"count": 0}

    def flaky_build(vid):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return None, "Temporary failure"
        return _make_dummy_result("Recovered"), None

    monkeypatch.setattr(indexer, "build_index_for_video", flaky_build)

    res1, err1 = indexer.get_or_build_index(video_id)
    assert res1 is None
    assert err1 == "Temporary failure"
    assert indexer._inflight == {}

    res2, err2 = indexer.get_or_build_index(video_id)
    assert err2 is None
    assert res2[0][0]["text"] == "Recovered"
    assert attempts["count"] == 2


def test_in_memory_and_disk_cache_fast_paths(monkeypatch):
    video_id = "sf_fast_001"
    expected = _make_dummy_result("Cached chunk")
    calls = []

    def fake_build(vid):
        calls.append(vid)
        return expected, None

    monkeypatch.setattr(indexer, "build_index_for_video", fake_build)

    # First call builds and populates both disk and in-memory caches
    res1, err1 = indexer.get_or_build_index(video_id)
    assert err1 is None and res1[0] == expected[0]
    assert len(calls) == 1

    # Second call hits in-memory cache without rebuilding
    res2, err2 = indexer.get_or_build_index(video_id)
    assert err2 is None and res2[0] == expected[0]
    assert len(calls) == 1

    # Clearing in-memory cache still hits disk cache without rebuilding
    cache.video_cache.clear()
    res3, err3 = indexer.get_or_build_index(video_id)
    assert err3 is None and res3[0] == expected[0]
    assert len(calls) == 1
