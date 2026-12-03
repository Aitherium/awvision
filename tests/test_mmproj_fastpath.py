"""Tests for resident awzeal 27L ViT mmproj discovery and critical-priority fast path."""
import io
import json
import sys
from pathlib import Path
from urllib.error import URLError

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import awvision  # noqa: E402
import awvision.vision as v  # noqa: E402


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def clean_mmproj(monkeypatch, tmp_path):
    for k in (
        "AWVISION_MMPROJ_URL",
        "AWZEAL_URL",
        "AWVISION_MMPROJ_MODEL",
        "AWVISION_MODEL",
        "AWVISION_URL",
        "AWVISION_API_KEY",
        "AWVISION_THINKING",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWVISION_CONFIG", str(tmp_path / "absent.json"))
    v._mmproj_cache.clear()
    yield
    v._mmproj_cache.clear()


def test_probe_mmproj_uses_health_fast_path(clean_mmproj, monkeypatch):
    seen = []

    def fake_open(req, timeout=1.5):
        url = req if isinstance(req, str) else req.full_url
        seen.append(url)
        return _Resp(json.dumps({
            "status": "ok",
            "model": "bonsai2.5-27b-5090",
            "mmproj": "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf",
            "vision": True,
        }).encode())

    monkeypatch.setattr(v, "_open", fake_open)
    assert v.probe_mmproj("http://127.0.0.1:8098") == "bonsai2.5-27b-5090"
    assert seen == ["http://127.0.0.1:8098/health"]


def test_probe_mmproj_returns_none_when_vision_disabled(clean_mmproj, monkeypatch):
    def fake_open(req, timeout=1.5):
        return _Resp(json.dumps({"status": "ok", "vision": False}).encode())

    monkeypatch.setattr(v, "_open", fake_open)
    assert v.probe_mmproj("http://127.0.0.1:8098") is None


def test_probe_mmproj_falls_back_to_v1_models(clean_mmproj, monkeypatch):
    def fake_open(req, timeout=1.5):
        url = req if isinstance(req, str) else req.full_url
        if url.endswith("/health"):
            raise URLError("no health")
        return _Resp(json.dumps({
            "data": [
                {"id": "text-only", "capabilities": {"vision": False}},
                {"id": "bonsai2.5-27b", "capabilities": {"vision": True}},
            ]
        }).encode())

    monkeypatch.setattr(v, "_open", fake_open)
    assert v.probe_mmproj("http://192.168.1.19:10000") == "bonsai2.5-27b"


def test_resolve_mmproj_prefers_5090_then_awnix0(clean_mmproj, monkeypatch):
    probed = []

    def fake_probe(ep, timeout=1.5):
        probed.append(ep)
        if ep == "http://192.168.1.19:10000":
            return "bonsai2.5-27b"
        return None

    monkeypatch.setattr(v, "probe_mmproj", fake_probe)
    ep, model = v.resolve_mmproj()
    assert (ep, model) == ("http://192.168.1.19:10000", "bonsai2.5-27b")
    assert probed == ["http://127.0.0.1:8098", "http://192.168.1.19:10000"]

    # Cached on second call
    ep2, model2 = v.resolve_mmproj()
    assert (ep2, model2) == (ep, model)
    assert len(probed) == 2


def test_resolve_mmproj_raises_when_none_answer(clean_mmproj, monkeypatch):
    monkeypatch.setattr(v, "probe_mmproj", lambda ep, timeout=5.0: None)
    with pytest.raises(v.VisionUnavailable):
        v.resolve_mmproj()


def test_resolve_mmproj_recovers_after_transient_failure(clean_mmproj, monkeypatch):
    """Transient VisionUnavailable must NOT be permanently cached."""
    attempts = {"n": 0}
    seen_timeouts = []

    def flaky_probe(ep, timeout=5.0):
        seen_timeouts.append(timeout)
        attempts["n"] += 1
        # First pass (both candidates) fails transiently; second pass succeeds on 5090.
        if attempts["n"] <= 2:
            return None
        return "bonsai2.5-27b-5090" if ep == "http://127.0.0.1:8098" else None

    monkeypatch.setattr(v, "probe_mmproj", flaky_probe)
    with pytest.raises(v.VisionUnavailable):
        v.resolve_mmproj()
    assert seen_timeouts[0] >= 5.0

    # Must recover immediately without manual cache clear
    ep, model = v.resolve_mmproj()
    assert (ep, model) == ("http://127.0.0.1:8098", "bonsai2.5-27b-5090")


def test_ask_mmproj_b64_sends_critical_priority_and_no_thinking(clean_mmproj, monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout=None, context=None):
        seen["url"] = req.full_url
        seen["headers"] = {k.lower(): val for k, val in req.header_items()}
        seen["body"] = json.loads(req.data.decode("utf-8"))
        seen["timeout"] = timeout
        return _Resp(json.dumps({
            "choices": [{"message": {"content": '{"mark_id": 2}'}}]
        }).encode())

    monkeypatch.setattr(v, "urlopen", fake_urlopen)
    monkeypatch.setattr(v, "resolve_mmproj", lambda: ("http://127.0.0.1:8098", "bonsai2.5-27b-5090"))

    out = awvision.ask_mmproj_b64("QUJD", "image/jpeg", "Find Submit", max_tokens=128, timeout=12.0)
    assert out == '{"mark_id": 2}'
    assert seen["url"] == "http://127.0.0.1:8098/v1/chat/completions"
    assert seen["headers"]["x-priority"] == "critical"
    assert seen["headers"]["x-caller-priority"] == "0"
    assert seen["body"]["model"] == "bonsai2.5-27b-5090"
    assert seen["body"]["enable_thinking"] is False
    assert seen["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["body"]["temperature"] == 0.0
    assert seen["body"]["max_tokens"] == 128
    assert seen["timeout"] == 12.0
    parts = seen["body"]["messages"][0]["content"]
    assert parts[0]["image_url"]["url"] == "data:image/jpeg;base64,QUJD"
    assert parts[1]["text"] == "Find Submit"
