"""Subaru angle-LKAS target shaping, before the standard angle and panda rate limits.

Both optional modes retain the controller's immediate driver override and hysteresis.
Torque blend also reduces the target error for moderate opposing torque.
"""
import numpy as np

STEER_FRAME_DT = 0.02  # ES_LKAS_ANGLE at 50 Hz
EASE_BACK_TIME = 1.0
TORQUE_BLEND_START = 60
TORQUE_BLEND_FULL = 100
TORQUE_FILTER_TAU = 0.1
TORQUE_FILTER_K = STEER_FRAME_DT / (TORQUE_FILTER_TAU + STEER_FRAME_DT)


def smoothstep(x: float) -> float:
  x = min(max(x, 0.), 1.)
  return x * x * (3. - 2. * x)


def blend_target(desired: float, measured: float, authority: float) -> float:
  """Angle target between the measured wheel (authority 0) and the model angle (authority 1)."""
  return measured + smoothstep(authority) * (desired - measured)


class OverrideRelease:
  def __init__(self):
    self.authority = 1.
    self.torque_filtered = 0.

  def update(self, lat_active: bool, overridden: bool, driver_torque: float, opposing: bool, torque_blend: bool,
             returning_to_center: bool = False) -> float:
    if overridden or returning_to_center:
      self.authority = 0.
      self.torque_filtered = 0.
    elif not lat_active:
      # Preserve a pending handoff across an interruption. A fresh engagement
      # with no previous override still starts at full authority.
      self.torque_filtered = 0.
    else:
      target = 1.
      if torque_blend:
        effective_torque = abs(driver_torque) if opposing else 0.
        self.torque_filtered += TORQUE_FILTER_K * (effective_torque - self.torque_filtered)
        target = float(np.interp(self.torque_filtered, [TORQUE_BLEND_START, TORQUE_BLEND_FULL], [1., 0.]))

      self.authority = min(target, self.authority + STEER_FRAME_DT / EASE_BACK_TIME)
    return self.authority
