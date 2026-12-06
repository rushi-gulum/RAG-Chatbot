import os
import sys
import tempfile
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from rag_pipeline import vision_cache  # noqa: E402


def _with_temp_cache(fn):
    old_dir = os.environ.get("VISION_CACHE_DIR")
    old_enabled = os.environ.get("VISION_CACHE")
    with tempfile.TemporaryDirectory() as tmpdir:
        os.environ["VISION_CACHE_DIR"] = tmpdir
        os.environ.pop("VISION_CACHE", None)
        try:
            fn(Path(tmpdir))
        finally:
            if old_dir is None:
                os.environ.pop("VISION_CACHE_DIR", None)
            else:
                os.environ["VISION_CACHE_DIR"] = old_dir
            if old_enabled is None:
                os.environ.pop("VISION_CACHE", None)
            else:
                os.environ["VISION_CACHE"] = old_enabled


def test_put_then_get_returns_text():
    def run(_tmpdir: Path):
        key = vision_cache.cache_key(b"img-bytes", "llava-1.5", "Describe this figure")
        assert vision_cache.get(key) is None
        vision_cache.put(key, "A bar chart showing revenue.")
        assert vision_cache.get(key) == "A bar chart showing revenue."

    _with_temp_cache(run)


def test_different_prompt_model_or_image_gives_different_key_and_miss():
    def run(_tmpdir: Path):
        base_key = vision_cache.cache_key(b"img-1", "model-a", "prompt-1")
        diff_prompt = vision_cache.cache_key(b"img-1", "model-a", "prompt-2")
        diff_model = vision_cache.cache_key(b"img-1", "model-b", "prompt-1")
        diff_image = vision_cache.cache_key(b"img-2", "model-a", "prompt-1")

        assert len({base_key, diff_prompt, diff_model, diff_image}) == 4

        vision_cache.put(base_key, "cached text")
        assert vision_cache.get(diff_prompt) is None
        assert vision_cache.get(diff_model) is None
        assert vision_cache.get(diff_image) is None

    _with_temp_cache(run)


def test_vision_cache_false_disables_get_and_put():
    def run(tmpdir: Path):
        key = vision_cache.cache_key(b"img", "model", "prompt")
        vision_cache.put(key, "stored before disable")
        assert vision_cache.get(key) == "stored before disable"

        os.environ["VISION_CACHE"] = "false"
        assert vision_cache.get(key) is None

        other_key = vision_cache.cache_key(b"img2", "model", "prompt")
        vision_cache.put(other_key, "should not be written")
        assert not (tmpdir / other_key[:2] / f"{other_key}.json").exists()

    _with_temp_cache(run)


def test_corrupted_json_is_a_miss_not_exception():
    def run(tmpdir: Path):
        key = vision_cache.cache_key(b"img", "model", "prompt")
        target = tmpdir / key[:2] / f"{key}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{not valid json", encoding="utf-8")

        assert vision_cache.get(key) is None

    _with_temp_cache(run)


def test_empty_text_is_not_stored():
    def run(tmpdir: Path):
        key = vision_cache.cache_key(b"img", "model", "prompt")
        vision_cache.put(key, "")
        assert vision_cache.get(key) is None
        assert not (tmpdir / key[:2] / f"{key}.json").exists()

    _with_temp_cache(run)


def test_file_lands_in_two_character_subdirectory():
    def run(tmpdir: Path):
        key = vision_cache.cache_key(b"img", "model", "prompt")
        vision_cache.put(key, "some description")
        expected = tmpdir / key[:2] / f"{key}.json"
        assert expected.is_file()
        assert len(expected.parent.name) == 2

    _with_temp_cache(run)


if __name__ == "__main__":
    import inspect
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and inspect.isfunction(f)]
    failed = 0
    for name, func in tests:
        try:
            func()
        except Exception as error:
            failed += 1
            print("FAIL", name, repr(error))
    print(len(tests) - failed, "passed", failed, "failed")
