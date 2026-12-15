"""Step 6: temporal smoothing across frames.

Each lane marking is stored as two numbers - its x position at the bottom and
at the top of the ROI - and smoothed with an exponential moving average.
A lane that disappears is *held* for a few frames (dashed markings!) and then
dropped; a measurement that jumps implausibly far is rejected as an outlier.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .config import Config


class LaneTrack:
    def __init__(self, cfg: Config, width: int):
        self.cfg = cfg
        self.width = width
        self.x: Optional[np.ndarray] = None   # [x_bottom, x_top]
        self.age = 0                           # frames since the last accepted measurement

    @property
    def valid(self) -> bool:
        return self.x is not None

    def reset(self) -> None:
        self.x, self.age = None, 0

    def update(self, meas: Optional[np.ndarray]) -> Optional[np.ndarray]:
        cfg = self.cfg
        if meas is not None:
            if self.x is None:
                self.x, self.age = meas.copy(), 0
            elif abs(meas[0] - self.x[0]) > (cfg.max_jump_frac + cfg.jump_growth_frac * self.age) * self.width:
                self.age += 1                                  # outlier -> treat as a miss
            else:
                self.x = (1 - cfg.alpha) * self.x + cfg.alpha * meas
                self.age = 0
        else:
            self.age += 1
        if self.age > cfg.max_hold:
            self.x = None
        return self.x
