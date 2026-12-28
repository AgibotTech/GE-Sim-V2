from unittest.mock import Mock

import numpy as np
import pytest

from gesim import video


@pytest.mark.parametrize(("height", "width", "views"), [(5, 7, 3), (6, 7, 2), (5, 8, 1)])
def test_video_preserves_odd_edges_after_tiling(monkeypatch, height, width, views):
    monkeypatch.setattr(video.shutil, "which", lambda _: None)
    writer = Mock()
    factory = Mock(return_value=writer)
    monkeypatch.setattr(video.cv2, "VideoWriter", factory)
    frames = np.zeros((1, 3, views, height, width), dtype=np.float32)
    frames[:, 0, -1, -1, -1] = 1.0
    video.save_video(frames, "example.mp4")

    tiled_width = width * views
    size = (tiled_width + tiled_width % 2, height + height % 2)
    assert factory.call_args.args[3] == size
    image = writer.write.call_args.args[0]
    assert image.shape == (size[1], size[0], 3)
    np.testing.assert_array_equal(image[-1, -1], [0, 0, 255])
    np.testing.assert_array_equal(image[height - 1, tiled_width - 1], [0, 0, 255])
