from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from app.llm_client import (
    embeddings_are_configured,
    generate_text_embeddings,
    get_embedding_config_status,
)


try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - depends on local optional package
    faiss = None


VECTOR_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "with",
}


def vector_features(text: str) -> list[str]:
    words = [
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 1 and token not in VECTOR_STOPWORDS
    ]
    features = list(words)
    features.extend(f"{left}_{right}" for left, right in zip(words, words[1:]))
    return features


def feature_bucket(feature: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little", signed=False)
    index = value % dimension
    sign = 1.0 if (value >> 63) == 0 else -1.0
    return index, sign


class VectorSearchIndex:
    def __init__(self, dimension: int = 1024):
        self.dimension = dimension
        self.backend = "not_loaded"
        self.matrix: np.ndarray | None = None
        self.index = None
        self.idf: dict[str, float] = {}
        self.external_embeddings = False
        self.embedding_provider = ""
        self.embedding_model = ""

    @property
    def ready(self) -> bool:
        return self.matrix is not None and len(self.matrix) > 0

    def build(self, texts: Iterable[str], cache_path: Path | None = None) -> None:
        texts = list(texts)
        if not texts:
            self.matrix = np.zeros((0, self.dimension), dtype=np.float32)
            self.backend = "empty"
            return

        if embeddings_are_configured() and os.environ.get("APR_DISABLE_EXTERNAL_VECTOR_EMBEDDINGS") != "1":
            try:
                matrix = self._build_external_embedding_matrix(texts, cache_path)
                self._set_matrix(matrix, external=True)
                return
            except Exception as exc:
                print(f"Embedding vector build failed; falling back to local hashed vectors: {exc}")

        self._build_hashed_matrix(texts)

    def _build_hashed_matrix(self, texts: list[str]) -> None:
        self.external_embeddings = False
        self.embedding_provider = "local"
        self.embedding_model = "hashed-tfidf"
        self.dimension = 1024
        feature_lists = [vector_features(text) for text in texts]
        doc_freq: Counter[str] = Counter()
        for features in feature_lists:
            doc_freq.update(set(features))

        doc_count = len(texts)
        self.idf = {
            feature: math.log(1 + (doc_count + 1) / (freq + 1))
            for feature, freq in doc_freq.items()
        }

        matrix = np.vstack([self._embed_features(features) for features in feature_lists]).astype(np.float32)
        self._set_matrix(matrix, external=False)

    def _build_external_embedding_matrix(self, texts: list[str], cache_path: Path | None) -> np.ndarray:
        status = get_embedding_config_status()
        provider = str(status.get("provider", ""))
        model = str(status.get("model", ""))
        if not provider or not model:
            raise RuntimeError("Embedding model is not configured.")

        cache = self._load_embedding_cache(cache_path, provider, model)
        items = cache.setdefault("items", {})
        hashes = [text_hash(text) for text in texts]
        missing_positions = [
            position
            for position, key in enumerate(hashes)
            if key not in items
        ]

        if missing_positions:
            batch_size = max(1, int(os.environ.get("OPENAI_EMBEDDING_BATCH_SIZE", "64")))
            for start in range(0, len(missing_positions), batch_size):
                positions = missing_positions[start : start + batch_size]
                vectors = self._generate_embeddings_with_retries([texts[position] for position in positions])
                for position, vector in zip(positions, vectors):
                    items[hashes[position]] = vector
                self._save_embedding_cache(cache_path, cache)

        matrix = np.array([items[key] for key in hashes], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts):
            raise RuntimeError("Embedding matrix has an unexpected shape.")

        self.external_embeddings = True
        self.embedding_provider = provider
        self.embedding_model = model
        self.dimension = int(matrix.shape[1])
        return normalize_matrix(matrix)

    def _set_matrix(self, matrix: np.ndarray, external: bool) -> None:
        self.matrix = matrix.astype(np.float32)

        if faiss is not None:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(self.matrix)
            backend_prefix = f"{self.embedding_provider}_embeddings" if external else "hashed"
            self.backend = backend_prefix + "+faiss"
        else:
            self.index = None
            backend_prefix = f"{self.embedding_provider}_embeddings" if external else "hashed"
            self.backend = backend_prefix + "+numpy"

    def search(
        self,
        query: str,
        allowed_indices: set[int] | None = None,
        limit: int = 50,
    ) -> list[tuple[int, float]]:
        if not self.ready or not query.strip():
            return []

        query_vector = self._embed_query(query)
        if not np.any(query_vector):
            return []

        limit = max(1, limit)
        allowed_indices = allowed_indices or None
        if self.index is not None and self.backend.endswith("+faiss"):
            search_limit = len(self.matrix) if allowed_indices else min(len(self.matrix), max(limit * 12, limit))
            scores, indices = self.index.search(query_vector.reshape(1, -1), search_limit)
            pairs = [
                (int(index), float(score))
                for index, score in zip(indices[0], scores[0])
                if index >= 0 and (allowed_indices is None or int(index) in allowed_indices)
            ]
            return pairs[:limit]

        scores = self.matrix @ query_vector
        if allowed_indices is not None:
            mask = np.full(scores.shape, -np.inf, dtype=np.float32)
            allowed = np.fromiter(allowed_indices, dtype=np.int64)
            if allowed.size == 0:
                return []
            mask[allowed] = scores[allowed]
            scores = mask

        result_limit = min(limit, len(scores))
        if result_limit <= 0:
            return []
        top_indices = np.argpartition(-scores, result_limit - 1)[:result_limit]
        top_indices = top_indices[np.argsort(-scores[top_indices])]
        return [(int(index), float(scores[index])) for index in top_indices if np.isfinite(scores[index])]

    def _embed_query(self, query: str) -> np.ndarray:
        if self.external_embeddings:
            try:
                vector = np.array(generate_text_embeddings([query])[0], dtype=np.float32)
                return normalize_vector(vector)
            except Exception as exc:
                print(f"Embedding query failed; vector search skipped: {exc}")
                return np.zeros(self.dimension, dtype=np.float32)
        return self._embed_features(vector_features(query))

    @staticmethod
    def _load_embedding_cache(cache_path: Path | None, provider: str, model: str) -> dict:
        if not cache_path or not cache_path.exists():
            return {"provider": provider, "model": model, "items": {}}
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"provider": provider, "model": model, "items": {}}
        if payload.get("provider") != provider or payload.get("model") != model:
            return {"provider": provider, "model": model, "items": {}}
        if not isinstance(payload.get("items"), dict):
            payload["items"] = {}
        return payload

    @staticmethod
    def _save_embedding_cache(cache_path: Path | None, payload: dict) -> None:
        if not cache_path:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    @staticmethod
    def _generate_embeddings_with_retries(texts: list[str]) -> list[list[float]]:
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                return generate_text_embeddings(texts)
            except RuntimeError as exc:
                last_error = exc
                message = str(exc)
                if "429" not in message and "Token limit is exceeded" not in message:
                    raise
                wait_seconds = retry_wait_seconds(message, attempt)
                print(f"Embedding batch rate-limited; retrying in {wait_seconds} seconds.")
                time.sleep(wait_seconds)
        raise RuntimeError(f"Embedding batch failed after retries: {last_error}")

    def _embed_features(self, features: list[str]) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        counts = Counter(features)
        for feature, count in counts.items():
            bucket, sign = feature_bucket(feature, self.dimension)
            vector[bucket] += sign * float(count) * self.idf.get(feature, 1.0)

        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    return vector.astype(np.float32)


def retry_wait_seconds(message: str, attempt: int) -> int:
    match = re.search(r"Try again in\s+(\d+)\s+seconds", message, re.IGNORECASE)
    if match:
        return min(90, max(1, int(match.group(1)) + 2))
    return min(60, 5 * (attempt + 1))
