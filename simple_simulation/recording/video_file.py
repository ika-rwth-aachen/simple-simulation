from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
from loguru import logger

from .recorder import Recorder
from .scene_painter import ScenePainter

if TYPE_CHECKING:
    from simple_simulation.simulation_core.scene import Scene


class VideoFile(Recorder):
    """
    Writes a run to an mp4 file. An existing file is replaced.
    """

    # Browsers and VSCode can play avc1, but the OpenCV packages from PyPI cannot
    # write it. It needs an OpenCV that was built from source.
    CODECS = ("avc1", "mp4v")

    def __init__(self, path: str | Path, fps: float = 40.0) -> None:
        self._path = Path(path)
        self._fps = fps
        self._painter = ScenePainter()
        self._writer = None
        self._image_shape = None

    def record(self, scene: Scene) -> None:
        image = self._painter.paint(scene)

        if self._writer is None:
            self._image_shape = image.shape
            self._writer = self._open_writer()

        if image.shape != self._image_shape:
            msg = f"The image size changed from {self._image_shape} to {image.shape}"
            raise RuntimeError(msg)

        self._writer.write(image)

    def close(self) -> None:
        self._painter.close()
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            logger.info("Video saved to {}", self._path)

    def _open_writer(self) -> cv2.VideoWriter:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.unlink(missing_ok=True)

        height, width = self._image_shape[:2]
        for codec in self.CODECS:
            writer = cv2.VideoWriter(
                str(self._path),
                cv2.VideoWriter_fourcc(*codec),
                self._fps,
                (width, height),
            )
            if writer.isOpened():
                return writer

        msg = f"OpenCV cannot write videos with any of the codecs {self.CODECS}"
        raise RuntimeError(msg)
