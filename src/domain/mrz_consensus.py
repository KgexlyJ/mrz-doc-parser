from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from src.domain.mrz_checksums import clean_mrz_line, fit_line_length
from src.domain.mrz_extractor import parse_mrz_lines, score_mrz
from src.domain.schemas import MRZData

_FORMAT_TARGET_LENGTHS: dict[str, int] = {
    "TD3": 44,
    "TD2": 36,
    "TD1": 30,
}


@dataclass(frozen=True)
class MRZFrameCandidate:
    """MRZ candidate lines extracted from a single camera frame with quality metadata."""

    lines: list[str]
    focus_score: float = 0.0
    frame_index: int = 0
    checksums_valid: bool = False
    checksum_score: int = -1
    parsed_mrz: Optional[MRZData] = None


@dataclass(frozen=True)
class MRZConsensusResult:
    """Aggregated result of multi-frame character-level MRZ majority voting."""

    mrz: Optional[MRZData]
    consensus_lines: list[str] = field(default_factory=list)
    frames_used: int = 0
    disagreements_resolved: int = 0


@dataclass
class _CharVoteStats:
    count: int = 0
    valid_count: int = 0
    checksum_score_sum: int = 0
    focus_sum: float = 0.0
    best_focus: float = 0.0
    min_frame_index: int = 0


def _infer_candidate_format(cleaned_lines: list[str]) -> Optional[str]:
    if len(cleaned_lines) == 2:
        avg_len = (len(cleaned_lines[0]) + len(cleaned_lines[1])) / 2.0
        if avg_len >= 40:
            return "TD3"
        if 32 <= avg_len < 40:
            return "TD2"
    elif len(cleaned_lines) == 3:
        avg_len = sum(len(line) for line in cleaned_lines) / 3.0
        if 26 <= avg_len <= 34:
            return "TD1"
    return None


def _align_line_to_reference(candidate: str, reference: str, target_len: int) -> str:
    """Align a slightly clipped or padded MRZ line to a reference line of exact ICAO length."""
    if len(candidate) == target_len:
        return candidate
    if abs(len(candidate) - target_len) > 4:
        return fit_line_length(candidate, target_len)

    if len(candidate) < target_len:
        missing = target_len - len(candidate)
        best_aligned = fit_line_length(candidate, target_len)
        best_matches = -1
        for pad_left in range(missing + 1):
            aligned = ("<" * pad_left) + candidate + ("<" * (missing - pad_left))
            matches = sum(1 for a, b in zip(aligned, reference) if a == b)
            if matches > best_matches:
                best_matches = matches
                best_aligned = aligned
        return best_aligned

    excess = len(candidate) - target_len
    best_aligned = candidate[:target_len]
    best_matches = -1
    for start in range(excess + 1):
        aligned = candidate[start : start + target_len]
        matches = sum(1 for a, b in zip(aligned, reference) if a == b)
        if matches > best_matches:
            best_matches = matches
            best_aligned = aligned
    return best_aligned


def _select_dominant_format_group(
    candidates: list[MRZFrameCandidate],
) -> tuple[str, list[tuple[MRZFrameCandidate, list[str], Optional[MRZData]]]]:
    """Group candidates by ICAO format and pick the strongest consensus group."""
    grouped: dict[str, list[tuple[MRZFrameCandidate, list[str], Optional[MRZData]]]] = defaultdict(list)
    for cand in candidates:
        cleaned = [clean_mrz_line(line) for line in cand.lines if line and line.strip()]
        fmt = _infer_candidate_format(cleaned)
        if fmt is None:
            continue
        parsed = cand.parsed_mrz if cand.parsed_mrz is not None else parse_mrz_lines(cleaned)
        grouped[fmt].append((cand, cleaned, parsed))

    if not grouped:
        return "", []

    def _group_rank(
        item: tuple[str, list[tuple[MRZFrameCandidate, list[str], Optional[MRZData]]]],
    ) -> tuple[int, int, float]:
        _, items = item
        valid_frames = sum(
            1 for c, _, p in items if c.checksums_valid or (p is not None and p.checksums_valid)
        )
        focus_total = sum(max(0.0, c.focus_score) for c, _, _ in items)
        return (len(items), valid_frames, focus_total)

    return max(grouped.items(), key=_group_rank)


def _accumulate_char_stats(
    aligned_items: list[tuple[MRZFrameCandidate, list[str], Optional[MRZData]]],
    row_idx: int,
    col_idx: int,
) -> dict[str, _CharVoteStats]:
    stats_by_char: dict[str, _CharVoteStats] = {}
    for cand, aligned_lines, parsed in aligned_items:
        ch = aligned_lines[row_idx][col_idx]
        is_valid = cand.checksums_valid or (parsed is not None and parsed.checksums_valid)
        chk_score = cand.checksum_score if cand.checksum_score >= 0 else max(0, score_mrz(parsed))
        focus = max(0.0, cand.focus_score)

        entry = stats_by_char.get(ch)
        if entry is None:
            stats_by_char[ch] = _CharVoteStats(
                count=1,
                valid_count=1 if is_valid else 0,
                checksum_score_sum=chk_score,
                focus_sum=focus,
                best_focus=focus,
                min_frame_index=cand.frame_index,
            )
        else:
            entry.count += 1
            entry.valid_count += 1 if is_valid else 0
            entry.checksum_score_sum += chk_score
            entry.focus_sum += focus
            entry.best_focus = max(entry.best_focus, focus)
            entry.min_frame_index = min(entry.min_frame_index, cand.frame_index)
    return stats_by_char


def _select_winning_char(stats_by_char: dict[str, _CharVoteStats]) -> str:
    return max(
        stats_by_char.items(),
        key=lambda item: (
            item[1].count,
            item[1].valid_count,
            item[1].checksum_score_sum,
            item[1].focus_sum,
            item[1].best_focus,
            -item[1].min_frame_index,
        ),
    )[0]


def _vote_character_matrix(
    aligned_items: list[tuple[MRZFrameCandidate, list[str], Optional[MRZData]]],
    num_lines: int,
    target_len: int,
) -> tuple[list[str], int]:
    """Perform character-level majority voting with quality tie-breaking."""
    consensus_lines: list[str] = []
    disagreements = 0

    for row_idx in range(num_lines):
        voted_chars: list[str] = []
        for col_idx in range(target_len):
            stats = _accumulate_char_stats(aligned_items, row_idx, col_idx)
            if len(stats) > 1:
                disagreements += 1
            voted_chars.append(_select_winning_char(stats))
        consensus_lines.append("".join(voted_chars))

    return consensus_lines, disagreements


def build_candidate_from_mrz(
    mrz: Optional[MRZData],
    focus_score: float = 0.0,
    frame_index: int = 0,
) -> Optional[MRZFrameCandidate]:
    """Build an MRZFrameCandidate from a parsed MRZData object."""
    if mrz is None or not mrz.raw_lines:
        return None
    return MRZFrameCandidate(
        lines=list(mrz.raw_lines),
        focus_score=focus_score,
        frame_index=frame_index,
        checksums_valid=mrz.checksums_valid,
        checksum_score=score_mrz(mrz),
        parsed_mrz=mrz,
    )


def _align_group_candidates(
    group: list[tuple[MRZFrameCandidate, list[str], Optional[MRZData]]],
    target_len: int,
) -> tuple[list[tuple[MRZFrameCandidate, list[str], Optional[MRZData]]], int]:
    def _anchor_rank(
        item: tuple[MRZFrameCandidate, list[str], Optional[MRZData]],
    ) -> tuple[int, int, int, float, int]:
        cand, raw_lines, parsed = item
        exact_len = 1 if all(len(line) == target_len for line in raw_lines) else 0
        is_valid = 1 if (cand.checksums_valid or (parsed is not None and parsed.checksums_valid)) else 0
        chk_score = cand.checksum_score if cand.checksum_score >= 0 else score_mrz(parsed)
        return (exact_len, is_valid, chk_score, cand.focus_score, -cand.frame_index)

    _, anchor_raw, _ = max(group, key=_anchor_rank)
    anchor_lines = [fit_line_length(line, target_len) for line in anchor_raw]

    aligned_items: list[tuple[MRZFrameCandidate, list[str], Optional[MRZData]]] = []
    for cand, raw_lines, parsed in group:
        aligned_lines = [
            _align_line_to_reference(line, anchor_lines[idx], target_len)
            for idx, line in enumerate(raw_lines)
        ]
        aligned_items.append((cand, aligned_lines, parsed))
    return aligned_items, len(anchor_lines)


def _find_best_individual(
    group: list[tuple[MRZFrameCandidate, list[str], Optional[MRZData]]],
) -> Optional[MRZData]:
    best_candidate: Optional[MRZData] = None
    best_score = -1
    for _, _, parsed in group:
        if parsed is None:
            continue
        cand_score = score_mrz(parsed)
        if cand_score > best_score:
            best_score = cand_score
            best_candidate = parsed
    return best_candidate


def resolve_mrz_consensus(candidates: list[MRZFrameCandidate]) -> MRZConsensusResult:
    """Resolve final MRZ across multiple sharp frames using character-level majority voting."""
    if not candidates:
        return MRZConsensusResult(mrz=None)

    fmt, group = _select_dominant_format_group(candidates)
    if not group or fmt not in _FORMAT_TARGET_LENGTHS:
        return MRZConsensusResult(mrz=None)

    target_len = _FORMAT_TARGET_LENGTHS[fmt]
    aligned_items, num_lines = _align_group_candidates(group, target_len)
    consensus_lines, disagreements = _vote_character_matrix(aligned_items, num_lines, target_len)
    consensus_mrz = parse_mrz_lines(consensus_lines)

    best_individual = _find_best_individual(group)
    if best_individual is not None and score_mrz(best_individual) > score_mrz(consensus_mrz):
        fallback_mrz = best_individual.model_copy(deep=True)
        fallback_mrz.corrections.append(
            f"Temporal consensus fallback across {len(group)} frames: kept highest-scoring valid frame"
        )
        return MRZConsensusResult(
            mrz=fallback_mrz,
            consensus_lines=list(fallback_mrz.raw_lines),
            frames_used=len(group),
            disagreements_resolved=disagreements,
        )

    if consensus_mrz is not None and len(group) > 1:
        consensus_mrz.corrections.append(
            f"Multi-frame temporal consensus across {len(group)} frames "
            f"({disagreements} character disagreements resolved)"
        )

    return MRZConsensusResult(
        mrz=consensus_mrz,
        consensus_lines=consensus_lines,
        frames_used=len(group),
        disagreements_resolved=disagreements,
    )
