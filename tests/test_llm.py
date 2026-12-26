import pytest

from app.llm import ModelOutputError, extract_json_object


def test_extract_json_from_surrounding_text():
    result = extract_json_object('prefix {"tool": "find_patient"} suffix')
    assert result == {"tool": "find_patient"}


def test_extract_json_rejects_invalid_text():
    with pytest.raises(ModelOutputError):
        extract_json_object("No structured output was generated.")


def test_model_load_is_serialized_across_threads():
    from threading import Lock, Thread
    from time import sleep
    from app.llm import LocalHuggingFaceModel

    model = LocalHuggingFaceModel(model_id="test-model")
    calls = []
    calls_lock = Lock()

    def fake_load():
        with calls_lock:
            calls.append("load")
        sleep(0.03)
        model._model = object()
        model._tokenizer = object()

    model._load_unlocked = fake_load
    workers = [Thread(target=model._load) for _ in range(6)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert calls == ["load"]
