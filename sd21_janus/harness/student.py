"""Structure32 harness functions used by this experiment."""
from pathlib import Path


def load_adapter(unet, directory, pipe=None):
    from peft import LoraConfig, set_peft_model_state_dict
    from safetensors.torch import load_file
    directory = Path(directory)
    native = directory / "adapter_model.safetensors"
    if not native.exists():
        if pipe is None:
            raise RuntimeError("Legacy adapter needs Diffusers pipeline loader")
        pipe.load_lora_weights(str(directory))
        return
    config = LoraConfig.from_pretrained(str(directory))
    unet.add_adapter(config)
    state = load_file(str(native))
    from peft import get_peft_model_state_dict
    expected = get_peft_model_state_dict(unet)
    if set(state) != set(expected) or any(state[k].shape != expected[k].shape for k in state):
        raise RuntimeError("Adapter tensor keys/shapes do not match its declared targets")
    result = set_peft_model_state_dict(unet, state)
    missing = [k for k in result.missing_keys if "lora_" in k]
    if result.unexpected_keys or missing:
        raise RuntimeError(f"Adapter did not load completely: {result.unexpected_keys}, {missing}")
