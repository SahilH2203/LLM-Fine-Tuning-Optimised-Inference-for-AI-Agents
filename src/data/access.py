from src.config import REVISION
from src.repro import Pending


def resolve_revisions(data):
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        raise Pending("Hugging Face authentication unavailable. Configure HF_TOKEN securely.")
    api = HfApi(token=token)
    resolved = {}
    checks = (
        ("model_revision", data["model"], "model"),
        ("tokenizer_revision", data["model"], "model"),
        ("dataset_revision", data["dataset"], "dataset"),
    )
    for key, repo, kind in checks:
        try:
            info = api.repo_info(repo, repo_type=kind, revision=data[key], token=token)
            api.auth_check(repo, repo_type=kind, token=token)
        except Exception as error:
            response = getattr(error, "response", None)
            code = getattr(response, "status_code", None)
            raise Pending(
                f"Hugging Face {key} access could not be verified ({code or type(error).__name__})."
            ) from None
        if not info.sha or not REVISION.fullmatch(info.sha):
            raise Pending(f"The Hub did not return an immutable {key}.")
        resolved[key] = info.sha
    return resolved
