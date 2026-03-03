from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class ClusterInfo:
    cluster_id: int
    member_indices: list[int]
    representative_index: int


def cluster_similar_messages(texts: list[str], threshold: float = 0.72) -> tuple[list[int], list[ClusterInfo]]:
    if not texts:
        return [], []
    if len(texts) == 1:
        return [0], [ClusterInfo(cluster_id=0, member_indices=[0], representative_index=0)]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    similarity = cosine_similarity(matrix)

    n = len(texts)
    visited = [False] * n
    cluster_ids = [-1] * n
    clusters: list[ClusterInfo] = []

    def dfs(start: int, members: list[int]) -> None:
        stack = [start]
        visited[start] = True
        while stack:
            idx = stack.pop()
            members.append(idx)
            neighbors = np.where(similarity[idx] >= threshold)[0].tolist()
            for nb in neighbors:
                if nb != idx and not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)

    cid = 0
    for i in range(n):
        if visited[i]:
            continue
        members: list[int] = []
        dfs(i, members)
        for m in members:
            cluster_ids[m] = cid

        if len(members) == 1:
            representative = members[0]
        else:
            sub_sim = similarity[np.ix_(members, members)]
            representative = members[int(np.argmax(sub_sim.mean(axis=1)))]

        clusters.append(ClusterInfo(cluster_id=cid, member_indices=sorted(members), representative_index=representative))
        cid += 1

    return cluster_ids, clusters
