from __future__ import annotations

import itertools
from typing import Callable, Iterator, Optional

from src.domain.mrz_checksums import DIGIT_CONFUSIONS, verify_check_digit

_OCR_B_TWIN_PAIRS: dict[str, str] = {
    "O": "0",
    "0": "O",
    "I": "1",
    "1": "I",
    "S": "5",
    "5": "S",
    "B": "8",
    "8": "B",
}


def _is_plausible_twin_combo(chars: list[str], positions: tuple[int, ...]) -> bool:
    """Allow multiple letter->digit fixes, restricting digit->letter to avoid mod-10 collisions."""
    d2l_positions = [pos for pos in positions if chars[pos].isdigit()]
    if len(d2l_positions) <= 1:
        return True
    return len(d2l_positions) == 2 and all(pos < 2 for pos in d2l_positions)


def generate_twin_variants(
    value: str,
    max_edits: int = 5,
    plausible_only: bool = False,
) -> Iterator[tuple[str, int]]:
    """Yield OCR-B twin substitution candidates (O<->0, I<->1, S<->5, B<->8) ordered by edit distance."""
    ambiguous_indices = [idx for idx, ch in enumerate(value) if ch in _OCR_B_TWIN_PAIRS]
    if not ambiguous_indices or max_edits <= 0:
        return

    limit = min(max_edits, len(ambiguous_indices))
    chars = list(value)
    for num_edits in range(1, limit + 1):
        for positions in itertools.combinations(ambiguous_indices, num_edits):
            if plausible_only and not _is_plausible_twin_combo(chars, positions):
                continue
            candidate = chars.copy()
            for pos in positions:
                candidate[pos] = _OCR_B_TWIN_PAIRS[candidate[pos]]
            yield "".join(candidate), num_edits


def _twin_candidate_score(original: str, candidate: str) -> tuple[int, int]:
    """Prefer letter->digit replacements and higher digit density on checksum ties."""
    letter_to_digit = sum(
        1 for orig, cand in zip(original, candidate) if orig != cand and orig.isalpha() and cand.isdigit()
    )
    digit_count = sum(1 for ch in candidate if ch.isdigit())
    return (letter_to_digit, digit_count)


def correct_field_with_checksum(
    field: str,
    check_char: str,
    max_edits: int = 5,
    extra_validator: Optional[Callable[[str, str], bool]] = None,
) -> tuple[str, str, bool]:
    """Heuristically correct OCR-B twin confusions in a field until its ICAO check digit passes."""
    norm_check = check_char.translate(DIGIT_CONFUSIONS)
    if verify_check_digit(field, norm_check):
        return field, norm_check, False

    if norm_check == "<" or not ("0" <= norm_check <= "9"):
        return field, norm_check, False

    best_fallback: Optional[str] = None
    best_fallback_edits: Optional[int] = None
    best_fallback_score: tuple[int, int] = (-1, -1)

    best_extra: Optional[str] = None
    best_extra_edits: Optional[int] = None
    best_extra_score: tuple[int, int] = (-1, -1)

    for candidate, num_edits in generate_twin_variants(field, max_edits=max_edits, plausible_only=True):
        if best_extra_edits is not None and num_edits > best_extra_edits:
            break
        if not verify_check_digit(candidate, norm_check):
            continue

        score = _twin_candidate_score(field, candidate)
        if extra_validator is not None and extra_validator(candidate, norm_check):
            if best_extra is None or score > best_extra_score:
                best_extra = candidate
                best_extra_edits = num_edits
                best_extra_score = score
        elif best_fallback_edits is None or num_edits == best_fallback_edits:
            if best_fallback is None or score > best_fallback_score:
                best_fallback = candidate
                best_fallback_edits = num_edits
                best_fallback_score = score

    if best_extra is not None:
        return best_extra, norm_check, True
    if best_fallback is not None:
        return best_fallback, norm_check, True
    return field, norm_check, False


def correct_against_composite(
    field: str,
    build_composite_fn: Callable[[str], str],
    composite_check: str,
    max_edits: int = 4,
) -> tuple[str, bool]:
    """Heuristically correct OCR-B twins in a field covered only by the composite check digit."""
    if all(ch == "<" for ch in field):
        return field, False

    best_candidate: Optional[str] = None
    best_edits: Optional[int] = None
    best_score: tuple[int, int] = (-1, -1)

    for candidate, num_edits in generate_twin_variants(field, max_edits=max_edits, plausible_only=True):
        if best_edits is not None and num_edits > best_edits:
            break
        if verify_check_digit(build_composite_fn(candidate), composite_check):
            score = _twin_candidate_score(field, candidate)
            if best_candidate is None or score > best_score:
                best_candidate = candidate
                best_edits = num_edits
                best_score = score

    if best_candidate is not None:
        return best_candidate, True
    return field, False
