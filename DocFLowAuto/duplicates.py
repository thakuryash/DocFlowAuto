"""Exact hashes and perceptual hashes. Suggestions never delete a file."""

from __future__ import annotations

import imagehash

from DocFLowAuto.models import DuplicateGroup, PageResult
from DocFLowAuto.quality import sharpness

NEAR_DISTANCE = 6


def phash_distance(first: str, second: str) -> int:
    return int(imagehash.hex_to_hash(first) - imagehash.hex_to_hash(second))


def mark_duplicates(items: list[PageResult]) -> list[DuplicateGroup]:
    for item in items:
        item.duplicate_group = None
        item.duplicate_note = None
        item.suggested_keep = True
    if len(items) < 2:
        return []
    parent = list(range(len(items)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for i, first in enumerate(items):
        for j in range(i + 1, len(items)):
            second = items[j]
            if first.source_path.resolve() == second.source_path.resolve():
                continue
            if not first.sha256 or not second.sha256:
                continue
            if first.sha256 == second.sha256:
                union(i, j)
                continue
            if first.phash and second.phash and phash_distance(first.phash, second.phash) <= NEAR_DISTANCE:
                union(i, j)

    clusters: dict[int, list[int]] = {}
    for index in range(len(items)):
        if parent[index] == index and all(find(other) != index or other == index for other in range(len(items))):
            pass
        root = find(index)
        clusters.setdefault(root, []).append(index)

    groups: list[DuplicateGroup] = []
    for number, indexes in enumerate(clusters.values(), start=1):
        if len(indexes) < 2:
            continue
        cluster = [items[index] for index in indexes]
        kind = "exact" if _cluster_has_exact_pair(cluster) else "near"
        keeper = sorted(
            cluster,
            key=lambda item: (-_sharp(item), -_pixels(item), item.source_path.name.lower()),
        )[0]
        group_id = f"{kind}-{number}"
        if kind == "exact":
            note = (
                f"Exact duplicate. Suggested keep: {keeper.source_path.name}. "
                "The original files are not deleted."
            )
        else:
            note = (
                f"Near duplicate. The clearer copy appears to be {keeper.source_path.name}. "
                "The original files are not deleted."
            )
        for item in cluster:
            item.duplicate_group = group_id
            item.duplicate_note = note
            item.suggested_keep = item.item_id == keeper.item_id
        groups.append(
            DuplicateGroup(
                kind=kind,
                item_ids=[item.item_id for item in cluster],
                suggested_keep_id=keeper.item_id,
                note=note,
            )
        )
    return groups


def _cluster_has_exact_pair(cluster: list[PageResult]) -> bool:
    for index, first in enumerate(cluster):
        for second in cluster[index + 1 :]:
            if first.source_path.resolve() != second.source_path.resolve() and first.sha256 == second.sha256:
                return True
    return False


def _sharp(item: PageResult) -> float:
    image = item.original_bgr if item.original_bgr is not None else item.processed_bgr
    if image is None:
        return 0.0
    return sharpness(image)


def _pixels(item: PageResult) -> int:
    image = item.original_bgr if item.original_bgr is not None else item.processed_bgr
    if image is None:
        return 0
    return int(image.shape[0] * image.shape[1])
