"""Process-local operator index, shared safely by concurrent benchmark tasks."""
from __future__ import annotations

import hashlib
import json
from threading import Lock

import numpy as np

_LOCK = Lock()
_CACHE: dict[tuple, dict[str, np.ndarray]] = {}


def operator_vectors(client, documents: list[tuple[str, str]]) -> tuple[dict, int]:
    config = getattr(client, "embed_conf", None)
    # Injected clients without a provider identity must never share vectors.
    provider = (getattr(config, "base_url", None), getattr(config, "model", None))
    if not all(provider):
        provider = ("injected", client)
    signature = hashlib.sha256(json.dumps(sorted(documents), ensure_ascii=False).encode()).hexdigest()
    key = (*provider, signature)
    with _LOCK:
        if key in _CACHE:
            return {name: vector.copy() for name, vector in _CACHE[key].items()}, 0
        vectors = {}
        dimension = None
        for offset in range(0, len(documents), 64):
            batch = documents[offset:offset + 64]
            array = np.asarray(client.embed([text for _, text in batch]), dtype=float)
            if array.ndim != 2 or array.shape[0] != len(batch) or not array.shape[1] or not np.isfinite(array).all():
                raise ValueError("Invalid operator embedding batch")
            if dimension is not None and array.shape[1] != dimension:
                raise ValueError("Inconsistent operator embedding dimensions")
            dimension = array.shape[1]
            vectors.update({name: row.copy() for (name, _), row in zip(batch, array)})
        # Cache only complete, validated indexes; failures remain retryable.
        if len(_CACHE) >= 16:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = vectors
        return {name: vector.copy() for name, vector in vectors.items()}, len(documents)
