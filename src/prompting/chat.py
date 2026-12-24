from src.repro import canonical

IGNORE = -100
SYSTEM_V1 = (
    "Choose only supplied tools. Copy supported values from the request and never invent "
    'required values. Return only a JSON object with a "calls" array. Each call must have '
    '"name" and "arguments". Return {"calls":[]} when no valid complete call is possible.'
)


class TokenBudgetError(ValueError):
    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


def messages(case):
    return [
        {"role": "system", "content": SYSTEM_V1},
        {
            "role": "user",
            "content": f"Available tools:\n{canonical(case['tools'])}\nRequest:\n{case['query']}",
        },
    ]


def prompt_ids(tokenizer, case):
    return tokenizer.apply_chat_template(messages(case), tokenize=True, add_generation_prompt=True)


def supervised_example(tokenizer, case, limits, sequence_length):
    prompt = messages(case)
    prefix = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    if len(prefix) > limits["input"]:
        raise TokenBudgetError("prompt_too_long", "Prompt exceeds its token budget")
    target = canonical(case["target"])
    conversation = [
        *prompt,
        {"role": "assistant", "content": target},
    ]
    ids = tokenizer.apply_chat_template(conversation, tokenize=True, add_generation_prompt=False)
    if ids[: len(prefix)] != prefix:
        raise ValueError("Native template completion does not preserve the inference prefix")
    try:
        eos = ids.index(tokenizer.eos_token_id, len(prefix))
    except ValueError:
        raise ValueError("Native assistant completion has no EOS token") from None
    # Qwen renders a newline after assistant EOS. Generation terminates at EOS.
    ids = ids[: eos + 1]
    completion = ids[len(prefix) :]
    if len(completion) < 2 or tokenizer.decode(completion[:-1]) != target:
        raise ValueError("Tokenized assistant content differs from the canonical target")
    if len(completion) > limits["output"]:
        raise TokenBudgetError("completion_too_long", "Completion exceeds its token budget")
    if len(ids) > sequence_length:
        raise TokenBudgetError("context_too_long", "Rendered example exceeds the training context")
    return {
        "input_ids": ids,
        "labels": [IGNORE] * len(prefix) + completion,
        "prompt_tokens": len(prefix),
        "target_tokens": len(completion),
    }


def padded(features, pad_id, minimum=0):
    width = max(minimum, *(len(row["input_ids"]) for row in features))
    batch = {"input_ids": [], "labels": [], "attention_mask": []}
    for row in features:
        ids, labels = row["input_ids"], row["labels"]
        extra = width - len(ids)
        batch["input_ids"].append(ids + [pad_id] * extra)
        batch["labels"].append(labels + [IGNORE] * extra)
        batch["attention_mask"].append([1] * len(ids) + [0] * extra)
    return batch


def verify_masks(rows, tokenizer):
    probe = padded(rows, tokenizer.pad_token_id, max(len(row["input_ids"]) for row in rows) + 1)
    for index, row in enumerate(rows):
        start, end = row["prompt_tokens"], len(row["input_ids"])
        labels, attention = probe["labels"][index], probe["attention_mask"][index]
        if (
            labels[:start] != [IGNORE] * start
            or labels[start:end] != row["input_ids"][start:]
            or labels[end:] != [IGNORE] * (len(labels) - end)
            or attention != [1] * end + [0] * (len(labels) - end)
            or labels[end - 1] != tokenizer.eos_token_id
            or start >= end - 1
            or any(value != tokenizer.pad_token_id for value in probe["input_ids"][index][end:])
        ):
            raise ValueError("Completion-only masking verification failed")
