"""Matching-oracle coverage supervision (MOCS) for end-to-end detectors.

``mocs.core``         matching oracle, valid targets, projection, effective target, second hypotheses
``mocs.losses``       level cross-entropy, pooled level sorting with memory, support hinge, gradient coupling
``mocs.hosts``        YOLO26 (boxes, keypoints, masks) and decoder-based detectors
``mocs.diagnostics``  gap accounting, headroom, candidate deficit, sharing census, wedge share
``mocs.evaluation``   official and exact average precision, pedestrian metrics
``mocs.verify``       recomputes the printed instances and tests the statements by enumeration
"""

from .config import MOCSConfig
from .core.profile import Profile

__all__ = ["MOCSConfig", "Profile"]
