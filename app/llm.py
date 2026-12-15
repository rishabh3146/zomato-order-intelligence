import os
from functools import lru_cache

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DEVICE = "cpu"
NUM_THREADS = 4


@lru_cache(maxsize=1)
def load_model():
    torch.set_num_threads(NUM_THREADS)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=False,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.float32,
        trust_remote_code=False,
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model

def generate(system_prompt, user_text, max_new_tokens=128):
    tokenizer, model = load_model()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[
        0, inputs["input_ids"].shape[-1]:
    ]

    return tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

CHALLENGER_ID = "Qwen/Qwen2.5-1.5B-Instruct"

CHALLENGER_REVISION = (
    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)

def resolve_challenger_device():

    requested = os.environ.get(
        "ZOMATO_LLM_DEVICE",
        "auto",
    ).strip().lower()

    if requested == "auto":
        return (
            "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

    if requested == "cpu":
        return "cpu"

    if requested == "mps":

        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "MPS was requested but is unavailable."
            )

        return "mps"

    raise ValueError(
        f"Unsupported LLM device: {requested!r}. "
        "Expected cpu, mps or auto."
    )


@lru_cache(maxsize=1)
def load_challenger():

    torch.set_num_threads(NUM_THREADS)

    device = resolve_challenger_device()

    tokenizer = AutoTokenizer.from_pretrained(
        CHALLENGER_ID,
        revision=CHALLENGER_REVISION,
        trust_remote_code=False,
    )

    model = AutoModelForCausalLM.from_pretrained(
        CHALLENGER_ID,
        revision=CHALLENGER_REVISION,
        dtype=torch.float16,
        trust_remote_code=False,
    )

    model.to(device)
    model.eval()

    assert next(model.parameters()).dtype == torch.float16
    assert next(model.parameters()).device.type == device

    return tokenizer, model

def challenger_generate(
    system_prompt,
    user_text,
    max_new_tokens=8,
):
    tokenizer, model = load_challenger()

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_text,
        },
    ]

    device = next(model.parameters()).device

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[
        0,
        inputs["input_ids"].shape[-1]:
    ].cpu()

    return tokenizer.decode(
        generated,
        skip_special_tokens=True,
    ).strip()
