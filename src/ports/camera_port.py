from __future__ import annotations

from typing import Any, Optional, Protocol


class CameraCapturePort(Protocol):
    """Port for direct USB/UVC camera device capture."""

    def open(
        self,
        device_id: int | str = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[int] = None,
    ) -> bool:
        """Open a camera device and apply optional capture properties."""
        ...

    def is_opened(self) -> bool:
        """Return True when the camera device is currently open and ready."""
        ...

    def read_frame(self) -> tuple[bool, Any]:
        """Capture a single BGR frame from the open camera device."""
        ...

    def get_resolution(self) -> tuple[int, int]:
        """Return current negotiated (width, height) of the camera stream."""
        ...

    def release(self) -> None:
        """Release the underlying camera device handle."""
        ...
