import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.config import load_config
from src.training.model import load_training_model


@pytest.mark.parametrize("method", ["lora", "qlora"])
def test_training_model_ownership(monkeypatch, method):
    config = load_config()
    config["revisions"] = {"model_revision": "a" * 40}
    settings = config["training"]
    base = SimpleNamespace(
        config=SimpleNamespace(use_cache=True),
        named_modules=lambda: [(name, None) for name in settings["adapter"]["target_modules"]],
    )
    from_pretrained = Mock(return_value=base)
    quantization_config = Mock()
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=from_pretrained),
            BitsAndBytesConfig=quantization_config,
        ),
    )
    peft = SimpleNamespace(
        LoraConfig=Mock(),
        get_peft_model=Mock(),
        prepare_model_for_kbit_training=Mock(),
    )
    monkeypatch.setitem(sys.modules, "peft", peft)
    torch = SimpleNamespace(float16=object())

    model, trainer_adapter = load_training_model(config, torch, method)

    assert base.config.use_cache is False
    assert from_pretrained.call_args.kwargs["torch_dtype"] is torch.float16
    assert from_pretrained.call_args.kwargs["device_map"] == {"": 0}
    peft.LoraConfig.assert_called_once_with(**settings["adapter"], task_type="CAUSAL_LM")
    peft.prepare_model_for_kbit_training.assert_not_called()
    if method == "qlora":
        quantization_config.assert_called_once_with(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        assert from_pretrained.call_args.kwargs["quantization_config"] is (
            quantization_config.return_value
        )
        assert model is base
        assert trainer_adapter is peft.LoraConfig.return_value
        peft.get_peft_model.assert_not_called()
    else:
        quantization_config.assert_not_called()
        peft.get_peft_model.assert_called_once_with(base, peft.LoraConfig.return_value)
        assert model is peft.get_peft_model.return_value
        assert trainer_adapter is None
