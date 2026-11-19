"""Contact-highlight overlay for the default (agentview) camera.

Two marker types, both purely geometric (no ground-truth label is leaked):
  * filled ring  - current finger/cube contact points (they ride with the fingers)
  * small cross  - the grasp contact points frozen in the *cube* frame at grasp time
                   (they ride with the cube)
When the cube slips, the crosses separate from the rings: the cue sits exactly at
the point of contact (Proximity Compatibility Principle).
"""

from __future__ import annotations

import cv2
import numpy as np
from robosuite.utils.camera_utils import project_points_from_world_to_camera

RING = (60, 255, 60)      # RGB
CROSS = (255, 140, 0)


def _px(points, world_to_px, h, w):
    if len(points) == 0:
        return np.zeros((0, 2), int)
    rc = project_points_from_world_to_camera(np.asarray(points), world_to_px, h, w)
    return rc[:, ::-1]  # (row, col) -> (x, y)


def _merge(xy, min_dist=4):
    """Contacts come in clusters (several per pad); keep one marker per cluster."""
    out = []
    for p in xy:
        if all(np.linalg.norm(p - q) > min_dist for q in out):
            out.append(p)
    return out


def draw_overlay(frames: np.ndarray, contacts, anchors, world_to_px) -> np.ndarray:
    n, h, w, _ = frames.shape
    scale = h / 480
    out = frames.copy()
    for i in range(n):
        img = np.ascontiguousarray(out[i])
        for x, y in _merge(_px(contacts[i], world_to_px, h, w)):
            cv2.circle(img, (int(x), int(y)), max(3, int(5 * scale)), RING, max(1, int(2 * scale)), cv2.LINE_AA)
        for x, y in _merge(_px(anchors[i], world_to_px, h, w)):
            s = max(3, int(4 * scale))
            cv2.line(img, (int(x - s), int(y)), (int(x + s), int(y)), CROSS, max(1, int(2 * scale)), cv2.LINE_AA)
            cv2.line(img, (int(x), int(y - s)), (int(x), int(y + s)), CROSS, max(1, int(2 * scale)), cv2.LINE_AA)
        out[i] = img
    return out
