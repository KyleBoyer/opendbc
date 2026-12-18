"""How Subaru angle-LKAS hands steering back after (or while) the driver overrides.

Without this, a driver override (torque above STEER_OVERRIDE_TORQUE_HIGH) drops the active request and
the command tracks the measured wheel. Holding a released wheel takes little effort, so torque falls
under STEER_OVERRIDE_TORQUE_LOW almost at once and the command then ramps back to the model angle at the
full angle rate limit. On a curve that snap-back can make the driver push past the override threshold
again, latching another override, and so on.

Two modes, picked by CarControlSP.subaruOverrideTorqueBlend:

* Ease-back (False): the override latch is unchanged, but after it clears, control authority ramps from
  0 to 1 over EASE_BACK_TIME instead of resuming at full strength on the first frame.
* Torque blend (True): there is no latch. Authority falls smoothly as (filtered, opposing) driver
  torque rises from TORQUE_BLEND_START to TORQUE_BLEND_FULL, and returns over AUTHORITY_RECOVER_TIME.

Authority only shapes the target handed to the normal angle limits. A target between the measured wheel
and the model angle never needs a faster rate than the model angle itself, so every frame still passes
through apply_std_steer_angle_limits() and the panda rate clamp. Going slower than the limits is always
allowed.
"""
import numpy as np

STEER_FRAME_DT = 0.02  # s, ES_LKAS_ANGLE is sent every STEER_STEP=2 frames at 100 Hz

# Ease-back
EASE_BACK_TIME = 1.0  # s from override release to full authority

# Torque blend (driver torque units from Steering_Torque, same as STEER_OVERRIDE_TORQUE_*)
TORQUE_BLEND_START = 60.   # authority starts to fall above this
TORQUE_BLEND_FULL = 140.   # authority is fully handed back (request dropped) at and above this
TORQUE_BLEND_RESUME_AUTHORITY = 0.05  # authority needed before the request is raised again (no chatter)
TORQUE_FILTER_TAU = 0.1    # s, low-pass on driver torque so sensor noise doesn't wobble the wheel
AUTHORITY_RECOVER_TIME = 1.0  # s from 0 to full authority once the driver lets go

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

  def update(self, lat_active: bool, overridden: bool, driver_torque: float, opposing: bool, torque_blend: bool) -> float:
    """Advance one steering frame and return authority in [0, 1].

    lat_active: CC.latActive (lateral wanted by openpilot, before any override handling)
    overridden: the ease-back override latch (ignored in torque blend mode)
    driver_torque: CS.out.steeringTorque
    opposing: whether this torque counts as an override (directional override aware)
    """
    if torque_blend:
      effective_torque = abs(driver_torque) if opposing else 0.
      self.torque_filtered += TORQUE_FILTER_K * (effective_torque - self.torque_filtered)
      target = float(np.interp(self.torque_filtered, [TORQUE_BLEND_START, TORQUE_BLEND_FULL], [1., 0.]))
      recover_step = STEER_FRAME_DT / AUTHORITY_RECOVER_TIME
    else:
      self.torque_filtered = 0.
      target = 0. if overridden else 1.
      recover_step = STEER_FRAME_DT / EASE_BACK_TIME

    if not lat_active:
      # engagement behavior is unchanged: lateral starts at full authority (rate limits still apply)
      self.authority = 1.
    else:
      # hand back immediately, take control back gradually
      self.authority = min(target, self.authority + recover_step)
    return self.authority
