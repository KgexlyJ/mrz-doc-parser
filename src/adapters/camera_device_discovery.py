from __future__ import annotations

from typing import Any, Optional, Protocol


class CameraProbePort(Protocol):
    def open(
        self,
        device_id: int | str = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[int] = None,
    ) -> bool: ...

    def get_resolution(self) -> tuple[int, int]: ...

    def release(self) -> None: ...


def parse_camera_device_id(raw_device: int | str) -> int | str:
    """Convert numeric string identifiers like '0' into integer device indices."""
    if isinstance(raw_device, int):
        return raw_device
    stripped = raw_device.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def list_available_cameras(
    max_index: int = 5,
    camera_factory: Optional[type[CameraProbePort]] = None,
) -> list[dict[str, Any]]:
    """Probe local USB/UVC camera indices and return metadata for available devices."""
    if camera_factory is None:
        from src.adapters.opencv_camera_adapter import OpenCVCameraAdapter

        factory: type[CameraProbePort] = OpenCVCameraAdapter
    else:
        factory = camera_factory

    devices: list[dict[str, Any]] = []
    for idx in range(max(0, max_index)):
        cam = factory()
        try:
            if cam.open(device_id=idx, width=None, height=None):
                width, height = cam.get_resolution()
                devices.append({"device_id": idx, "width": width, "height": height})
        finally:
            cam.release()
    return devices
