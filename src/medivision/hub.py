"""Downloads weights from Hugging Face, once; later calls use the local cache."""
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError


def download(repo, filename, revision=None):
    try:
        return hf_hub_download(repo, filename, revision=revision)
    except LocalEntryNotFoundError as e:
        raise ConnectionError(f"{filename} is not in the local cache and Hugging Face cannot be reached") from e
