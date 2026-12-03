"""Build item representations from the fixed public film catalog."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.sparse import csr_matrix, issparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import Film, Profile


MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
MAX_TOKENS = 768


def genre_vectors(films: tuple[Film, ...]) -> np.ndarray:
    genres = {genre for film in films for genre in film.genres}
    columns = {genre: i for i, genre in enumerate(sorted(genres))}
    vectors = np.zeros((len(films), len(genres)), dtype=np.float32)
    for i, film in enumerate(films):
        vectors[i, [columns[genre] for genre in film.genres]] = 1
    return normalize(vectors)


def lexical_vectors(documents: list[str]) -> csr_matrix:
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=60_000, sublinear_tf=True, dtype=np.float32
    ).fit_transform(documents)


def semantic_vectors(documents: list[str], cache_dir: Path, device: str, batch_size: int) -> np.ndarray:
    digest = sha256()
    digest.update(f"{MODEL_ID}@{MODEL_REVISION}/{MAX_TOKENS}/last-token-v1".encode())
    for doc in documents:
        digest.update(doc.encode("utf-8") + b"\0")
    cache = cache_dir / f"qwen-{digest.hexdigest()[:20]}.npy"
    if cache.is_file():
        return np.load(cache, allow_pickle=False)

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("Install the semantic model dependencies with pip install -e '.[qwen]'.") from error

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or --device auto.")
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, padding_side="left", trust_remote_code=False
    )
    model = AutoModel.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, torch_dtype=dtype, trust_remote_code=False
    ).to(device).eval()
    print(f"Encoding {len(documents):,} public movie documents with {MODEL_ID} on {device}", flush=True)
    batches = []
    with torch.inference_mode():
        for start in range(0, len(documents), batch_size):
            inputs = tokenizer(
                documents[start:start + batch_size],
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            ).to(device)
            hidden = model(**inputs, use_cache=False).last_hidden_state
            batches.append(torch.nn.functional.normalize(hidden[:, -1].float(), dim=1).cpu().numpy())
            if start // batch_size % 50 == 0:
                print(f"  {min(start + batch_size, len(documents)):,}/{len(documents):,}", flush=True)
    vectors = np.concatenate(batches)
    if not np.isfinite(vectors).all():
        raise RuntimeError("The semantic model returned non-finite embeddings.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_dir, delete=False) as temporary:
        partial = Path(temporary.name)
        np.save(temporary, vectors, allow_pickle=False)
    try:
        partial.replace(cache)
    finally:
        partial.unlink(missing_ok=True)
    return vectors


def profile_affinity(profiles: tuple[Profile, ...], items: np.ndarray | csr_matrix) -> np.ndarray:
    row_indices = np.repeat(np.arange(len(profiles)), [len(profile.history) for profile in profiles])
    col_indices = [rating.item for profile in profiles for rating in profile.history]
    histories = csr_matrix(
        (np.ones(len(col_indices), dtype=np.float32), (row_indices, col_indices)),
        shape=(len(profiles), items.shape[0]),
    )
    user_vectors = normalize(histories @ items)
    affinity = user_vectors @ items.T
    return affinity.toarray() if issparse(affinity) else affinity
