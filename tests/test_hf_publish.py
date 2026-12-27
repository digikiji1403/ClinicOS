from pathlib import Path

from scripts.push_to_hf import is_publishable_file, build_model_card


def test_model_upload_filter_keeps_weights_and_tokenizer_only():
    assert is_publishable_file(Path("adapter_model.safetensors"))
    assert is_publishable_file(Path("tokenizer.json"))
    assert is_publishable_file(Path("tokenizer_config.json"))
    assert is_publishable_file(Path("model.gguf"))
    assert is_publishable_file(Path("model.onnx"))
    assert not is_publishable_file(Path("checkpoint-100/adapter_model.safetensors"))
    assert not is_publishable_file(Path("optimizer.pt"))
    assert not is_publishable_file(Path("trainer_state.json"))
    assert not is_publishable_file(Path("__pycache__/module.pyc"))
    assert not is_publishable_file(Path("training.log"))


def test_adapter_model_card_has_metadata_and_safe_scope():
    card = build_model_card("demo/clinicos", "Qwen/Qwen3-1.7B", False)
    assert "license: apache-2.0" in card
    assert "base_model: Qwen/Qwen3-1.7B" in card
    assert "PEFT/LoRA adapter" in card
    assert "not for diagnosis" in card
    assert "PeftModel.from_pretrained" in card
