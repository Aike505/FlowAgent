"""CRAFT-inspired multi-view retrieval with an explicit, auditable vote."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import re

import numpy as np


def vote_rank(rankings, limit=3, minimum_votes=2):
    votes, reciprocal = Counter(), defaultdict(float)
    for ranked in rankings:
        for rank, name in enumerate(dict.fromkeys(ranked)):
            votes[name] += 1
            reciprocal[name] += 1 / (60 + rank + 1)
    selected = sorted((n for n in votes if votes[n] >= minimum_votes),
                      key=lambda n: (-votes[n], -reciprocal[n], n))[:limit]
    return selected, {n: {"votes": votes[n], "tie_break_rrf": reciprocal[n]} for n in votes}


class MultiViewIndex:
    views = ("question", "name", "card")

    def __init__(self, cards, client, view_limits=(10, 5, 10)):
        self.cards = cards
        self.names = sorted(cards)
        if not cards or len(view_limits) != 3 or any(k < 1 for k in view_limits):
            raise ValueError("Multi-view index requires cards and three positive limits")
        # Full CRAFT 10/5/10 is used for a substantive library (N >= 20).
        # For small libraries, avoid two nearly-all-library views granting free votes.
        cap = len(cards) if len(cards) >= 20 else max(1, len(cards) // 3)
        self.view_k = tuple(min(int(k), cap) for k in view_limits)
        texts = [self.document(cards[name], view) for view in self.views for name in self.names]
        vectors = []
        for offset in range(0, len(texts), 32):
            part = client.embed(texts[offset:offset + 32])
            if len(part) != len(texts[offset:offset + 32]):
                raise RuntimeError("Library embedding batch failed; no silent retrieval fallback")
            vectors.extend(part)
        array = self.normalized(vectors)
        self.vectors = {view: array[i * len(cards):(i + 1) * len(cards)]
                        for i, view in enumerate(self.views)}

    @staticmethod
    def document(card, view):
        if view == "question":
            return card["source_question"]
        if view == "name":
            return card["name"].replace("_", " ")
        return json.dumps({k: card.get(k) for k in (
            "description", "parameters", "returns", "statistical_assumptions", "constraints")},
                          ensure_ascii=False, sort_keys=True)

    @staticmethod
    def normalized(vectors):
        array = np.asarray(vectors, dtype=float)
        if array.ndim != 2 or not np.isfinite(array).all():
            raise ValueError("Invalid embedding matrix")
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("Zero embedding vector")
        return array / norms

    def retrieve(self, intents, client, *, per_intent=3, max_candidates=16, minimum_votes=2):
        if not 1 <= len(intents) <= 12:
            raise ValueError("Expected 1-12 retrieval intents")
        queries = [str(intent[view]) for intent in intents for view in self.views]
        raw = client.embed(queries)
        if len(raw) != len(queries):
            raise RuntimeError("Query embedding batch failed")
        q = self.normalized(raw)
        trace, total_votes, total_rrf = [], Counter(), defaultdict(float)
        for index, intent in enumerate(intents):
            rankings, scores = [], {}
            for offset, (view, k) in enumerate(zip(self.views, self.view_k)):
                similarities = self.vectors[view] @ q[index * 3 + offset]
                indices = sorted(range(len(self.names)), key=lambda n: (-similarities[n], self.names[n]))[:k]
                ranked = [self.names[n] for n in indices]
                rankings.append(ranked)
                scores[view] = [{"name": self.names[n], "cosine": float(similarities[n])} for n in indices]
            selected, votes = vote_rank(rankings, per_intent, minimum_votes=minimum_votes)
            for name in selected:
                total_votes[name] += votes[name]["votes"]
                total_rrf[name] += votes[name]["tie_break_rrf"]
            trace.append({"intent": intent, "view_rankings": scores,
                          "votes": votes, "selected": selected})
        selected = sorted(total_votes, key=lambda n: (-total_votes[n], -total_rrf[n], n))[:max_candidates]
        return selected, trace


def bm25_rank(query, documents, limit=16):
    """Single-view lexical control; not CRAFT's dense SimCSE implementation."""
    def tokens(text):
        return re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))
    docs = {name: tokens(text) for name, text in documents.items()}
    n = len(docs)
    avg = sum(map(len, docs.values())) / max(1, n)
    df = Counter(word for doc in docs.values() for word in set(doc))
    scores = {}
    for name, words in docs.items():
        counts = Counter(words)
        score = 0
        for word in set(tokens(query)):
            freq = counts[word]
            idf = np.log(1 + (n - df[word] + .5) / (df[word] + .5))
            score += idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * len(words) / max(avg, 1)))
        scores[name] = float(score)
    return sorted(scores, key=lambda name: (-scores[name], name))[:limit], scores
