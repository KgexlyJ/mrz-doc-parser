from __future__ import annotations

import cv2
import numpy as np
import pytest
from src.adapters.camera_auto_trigger import FrameStabilityDetector
from src.adapters.document_presence_gate import validate_document_presence


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance_ms(self, ms: int) -> None:
        self.now += ms / 1000.0


def _draw_rotated_card(
    frame_shape: tuple[int, int],
    center: tuple[float, float],
    size: tuple[float, float],
    angle_deg: float = 0.0,
    bg_color: int = 40,
    doc_color: int = 235,
) -> np.ndarray:
    frame = np.full((frame_shape[0], frame_shape[1], 3), bg_color, dtype=np.uint8)
    rect = (center, size, angle_deg)
    box = np.int32(np.round(cv2.boxPoints(rect)))
    cv2.fillPoly(frame, [box], (doc_color, doc_color, doc_color))
    return frame


def test_empty_desk_and_textured_desk_are_rejected() -> None:
    empty_desk = np.full((480, 640, 3), 55, dtype=np.uint8)
    res_empty = validate_document_presence(empty_desk)
    assert res_empty.is_present is False
    assert res_empty.rejection_reason == "no_contour"

    rng = np.random.default_rng(42)
    noisy_desk = np.clip(60 + rng.normal(0, 6, size=(480, 640, 3)), 0, 255).astype(np.uint8)
    for x in range(40, 600, 110):
        cv2.line(noisy_desk, (x, 20), (x + 15, 45), (90, 90, 90), 1)
    res_noisy = validate_document_presence(noisy_desk)
    assert res_noisy.is_present is False

    with pytest.raises(ValueError, match="empty"):
        validate_document_presence(np.empty((0, 0, 3), dtype=np.uint8))


def test_rejects_small_area_and_invalid_aspect_ratio_and_irregular_shapes() -> None:
    # ~12% area with TD3 aspect ratio -> rejected due to <= 20% area threshold
    small_doc = _draw_rotated_card((480, 640), center=(320.0, 240.0), size=(224.0, 160.0))
    res_small = validate_document_presence(small_doc)
    assert res_small.is_present is False
    assert res_small.rejection_reason == "area_too_small"
    assert res_small.area_ratio < 0.20

    # Square (~1.0 aspect ratio) covering ~35% of frame -> rejected
    square_obj = _draw_rotated_card((480, 640), center=(320.0, 240.0), size=(330.0, 330.0))
    res_square = validate_document_presence(square_obj)
    assert res_square.is_present is False
    assert res_square.rejection_reason == "invalid_aspect_ratio"

    # Thin strip (~3.5 aspect ratio) covering ~24% of frame -> rejected
    strip_obj = _draw_rotated_card((480, 640), center=(320.0, 240.0), size=(510.0, 145.0))
    res_strip = validate_document_presence(strip_obj)
    assert res_strip.is_present is False
    assert res_strip.rejection_reason == "invalid_aspect_ratio"

    # L-shaped object on desk -> non-rectangular
    l_shape = np.full((480, 640, 3), 40, dtype=np.uint8)
    cv2.rectangle(l_shape, (100, 80), (145, 380), (235, 235, 235), -1)
    cv2.rectangle(l_shape, (100, 335), (500, 380), (235, 235, 235), -1)
    res_l = validate_document_presence(l_shape)
    assert res_l.is_present is False


def test_accepts_td3_passport_and_td1_id_including_rotated_and_high_res() -> None:
    # TD3 passport (~1.42 aspect ratio), ~41% of 640x480 frame
    td3 = _draw_rotated_card((480, 640), center=(320.0, 240.0), size=(420.0, 300.0), angle_deg=8.0)
    res_td3 = validate_document_presence(td3)
    assert res_td3.is_present is True
    assert res_td3.document_format_hint == "TD3"
    assert res_td3.area_ratio > 0.20
    assert res_td3.aspect_ratio is not None and 1.35 <= res_td3.aspect_ratio <= 1.48
    assert res_td3.contour_points is not None and len(res_td3.contour_points) == 4
    assert res_td3.bounding_box is not None

    # TD1 EU ID card (~1.586 aspect ratio), ~38% of 1080x1920 frame
    td1 = _draw_rotated_card((1080, 1920), center=(960.0, 540.0), size=(1110.0, 700.0), angle_deg=-6.0)
    res_td1 = validate_document_presence(td1)
    assert res_td1.is_present is True
    assert res_td1.document_format_hint == "TD1"
    assert res_td1.area_ratio > 0.20
    assert res_td1.aspect_ratio is not None and 1.50 <= res_td1.aspect_ratio <= 1.66
    assert res_td1.contour_points is not None and len(res_td1.contour_points) == 4


def test_stability_detector_blocks_static_empty_desk_with_sharp_texture() -> None:
    clock = _FakeClock()
    detector = FrameStabilityDetector(
        motion_threshold=5.0,
        focus_threshold=20.0,
        stability_window_ms=400,
        warmup_frames=0,
        startup_delay_ms=0,
        clock=clock,
    )

    # Static desk with sharp small scratches/text (no valid >20% document contour)
    desk = np.full((480, 640, 3), 50, dtype=np.uint8)
    for y in range(100, 350, 40):
        cv2.putText(desk, "DESK SCRATCH", (180, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

    for _ in range(5):
        status = detector.evaluate(desk)
        assert status.is_motion_stable is True or status.motion_score == float("inf")
        assert status.is_focused is True
        assert status.is_document_present is False
        assert status.stable_elapsed_ms == 0
        assert status.triggered is False
        clock.advance_ms(200)

    # Now place a valid TD1 ID card on the desk -> should trigger after 400 ms
    id_frame = _draw_rotated_card((480, 640), center=(320.0, 240.0), size=(428.0, 270.0))
    cv2.putText(id_frame, "IDDEU<<MUSTERMANN", (140, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)

    s_start = detector.evaluate(id_frame)
    assert s_start.is_document_present is True
    assert s_start.document_format_hint == "TD1"
    assert s_start.triggered is False

    clock.advance_ms(200)
    assert detector.evaluate(id_frame).stable_elapsed_ms == 0  # first frame with card moved vs desk

    clock.advance_ms(200)
    assert detector.evaluate(id_frame).stable_elapsed_ms == 200

    clock.advance_ms(200)
    s_done = detector.evaluate(id_frame)
    assert s_done.stable_elapsed_ms == 400
    assert s_done.triggered is True


def test_accepts_handheld_document_with_edge_gap_or_finger_occlusion() -> None:
    # Simulate a passport held by hand where thumb/glare washes out part of one edge
    frame = _draw_rotated_card((480, 640), center=(320.0, 240.0), size=(420.0, 300.0))
    # Draw dark thumb overlapping the right edge so outer Canny loop is broken (>15px gap)
    cv2.rectangle(frame, (485, 190), (545, 290), (40, 40, 40), -1)

    res = validate_document_presence(frame)
    assert res.is_present is True
    assert res.document_format_hint == "TD3"
    assert res.area_ratio > 0.20


def test_1080p_handheld_triggers_with_default_thresholds_and_minor_jitter() -> None:
    clock = _FakeClock()
    detector = FrameStabilityDetector(warmup_frames=0, startup_delay_ms=0, clock=clock)

    base = _draw_rotated_card((1080, 1920), center=(960.0, 540.0), size=(1100.0, 760.0))
    for idx, y in enumerate(range(300, 820, 75)):
        cv2.putText(
            base,
            f"P<RUSIVANOV<<IVAN<{idx:04d}<<<<1234567890",
            (500, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (20, 20, 20),
            3,
            cv2.LINE_AA,
        )
    # Simulate realistic 1080p webcam lens softness (blurry enough that raw 1080p Laplacian drops)
    soft_1080p = cv2.GaussianBlur(base, (5, 5), 1.2)
    jittered = np.roll(soft_1080p, shift=3, axis=1)

    s1 = detector.evaluate(soft_1080p)
    assert s1.is_document_present is True
    assert s1.is_focused is True

    clock.advance_ms(100)
    s2 = detector.evaluate(jittered)
    assert s2.is_motion_stable is True
    assert s2.is_focused is True
    assert s2.is_document_present is True

    clock.advance_ms(200)
    assert detector.evaluate(soft_1080p).stable_elapsed_ms == 200

    clock.advance_ms(200)
    s_final = detector.evaluate(jittered)
    assert s_final.stable_elapsed_ms == 400
    assert s_final.triggered is True
