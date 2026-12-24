from time import perf_counter

from src.prompting.chat import prompt_ids


def generate(model, tokenizer, cases, config, torch, *, evaluation=False):
    model.eval()
    torch.cuda.synchronize()
    started = perf_counter()
    outputs = []
    with (
        torch.inference_mode(),
        torch.autocast(device_type="cuda", dtype=torch.float16, enabled=evaluation),
    ):
        for case in cases:
            prefix = prompt_ids(tokenizer, case)
            if len(prefix) > config["limits"]["input"]:
                raise ValueError("Generation prompt exceeded the configured limit")
            ids = torch.tensor([prefix], device="cuda:0")
            generated = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=config["limits"]["output"],
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )[0, len(prefix) :]
            response = tokenizer.decode(generated, skip_special_tokens=True).strip()
            if not response:
                raise RuntimeError("The generation check returned an empty response")
            outputs.append(
                {
                    "id": case["id"],
                    "prompt_tokens": len(prefix),
                    "completion_tokens": len(generated),
                    "response": response,
                    "target": case["target"],
                }
            )
    torch.cuda.synchronize()
    return {"generation_seconds": perf_counter() - started, "cases": outputs}
