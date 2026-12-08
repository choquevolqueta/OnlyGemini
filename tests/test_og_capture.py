import importlib
import json
import sys
import types
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT.parent))

og_capture = importlib.import_module(f"{_ROOT.name}.nodes.og_capture")
OGCapture = og_capture.OGCapture


class FakeVideo:
    def __init__(self, data=b"fake mp4"):
        self.data = data
        self.saved_path = None

    def get_dimensions(self):
        return (16, 16)

    def save_to(self, path, format, codec):
        self.saved_path = path
        Path(path).write_bytes(self.data)


def _fake_comfy_modules(monkeypatch):
    comfy = types.ModuleType("comfy_api")
    latest = types.ModuleType("comfy_api.latest")
    latest.Types = types.SimpleNamespace(
        VideoContainer=types.SimpleNamespace(MP4="mp4"),
        VideoCodec=types.SimpleNamespace(AUTO="auto"),
    )
    comfy.latest = latest
    monkeypatch.setitem(sys.modules, "comfy_api", comfy)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", latest)


def _fake_folder_paths(monkeypatch, tmp_path, out_dir):
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: str(tmp_path)
    folder_paths.get_save_image_path = lambda prefix, out, w, h: (
        str(out_dir),
        "capture",
        1,
        "og",
        prefix,
    )
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)


def test_capture_saves_video_text_and_json(monkeypatch, tmp_path):
    out_dir = tmp_path / "og"
    out_dir.mkdir()
    _fake_comfy_modules(monkeypatch)
    _fake_folder_paths(monkeypatch, tmp_path, out_dir)

    video = FakeVideo()
    result = OGCapture().save(
        video=video,
        interaction_id="interaction-123",
        filename_prefix="og/capture",
        save_json=True,
        response_json='{"id": "interaction-123", "output_text": "hola"}',
    )

    assert (out_dir / "capture_00001_.mp4").read_bytes() == b"fake mp4"
    assert (out_dir / "capture_00001_.txt").read_text(encoding="utf-8") == "interaction-123"
    data = json.loads((out_dir / "capture_00001_.json").read_text(encoding="utf-8"))
    assert data["id"] == "interaction-123"
    assert result["result"][1] == "interaction-123"
    assert result["ui"]["text"] == ["interaction-123"]


def test_capture_can_skip_json(monkeypatch, tmp_path):
    out_dir = tmp_path / "og"
    out_dir.mkdir()
    _fake_comfy_modules(monkeypatch)
    _fake_folder_paths(monkeypatch, tmp_path, out_dir)

    OGCapture().save(
        video=FakeVideo(),
        interaction_id="interaction-456",
        filename_prefix="og/capture",
        save_json=False,
        response_json='{"id": "interaction-456"}',
    )

    assert (out_dir / "capture_00001_.txt").read_text(encoding="utf-8") == "interaction-456"
    assert not (out_dir / "capture_00001_.json").exists()


def test_capture_is_an_output_node():
    assert OGCapture.OUTPUT_NODE is True
    assert OGCapture.INPUT_TYPES()["required"]["video"] == ("VIDEO",)
    assert OGCapture.INPUT_TYPES()["required"]["interaction_id"][1]["forceInput"] is True
