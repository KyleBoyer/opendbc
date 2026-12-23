import unittest
from opendbc.testing import parameterized

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, structs
from opendbc.car.can_definitions import CanData
from opendbc.car.lateral import apply_std_steer_angle_limits
from opendbc.car.subaru.carcontroller import (CarController, LKAS_ANGLE_MAX_ACTIVE, LKAS_ANGLE_YIELD_RELEASE,
                                              STEER_OVERRIDE_TORQUE_HIGH, STEER_OVERRIDE_TORQUE_LOW)
from opendbc.car.subaru.fingerprints import FW_VERSIONS
from opendbc.car.subaru.override_release import EASE_BACK_TIME, STEER_FRAME_DT
from opendbc.car.subaru.interface import CarInterface
from opendbc.car.subaru.values import CAR, CanBus, CarControllerParams, DBC, SubaruSafetyFlags

EASE_FRAMES = round(EASE_BACK_TIME / STEER_FRAME_DT)


class TestSubaruFingerprint(unittest.TestCase):
  def test_fw_version_format(self):
    for platform, fws_per_ecu in FW_VERSIONS.items():
      for (ecu, _, _), fws in fws_per_ecu.items():
        fw_size = len(fws[0])
        for fw in fws:
          assert len(fw) == fw_size, f"{platform} {ecu}: {len(fw)} {fw_size}"


class TestSubaruAngleLimits(unittest.TestCase):
  def test_full_low_speed_angle_range(self):
    limits = CarControllerParams.ANGLE_LIMITS

    assert apply_std_steer_angle_limits(600, 540, 0, 0, True, limits) == 545
    assert apply_std_steer_angle_limits(-600, -540, 0, 0, True, limits) == -545


class TestSubaruAngleClamp(unittest.TestCase):
  """Drive the real controller and decode ES_LKAS_ANGLE to verify EPS fault avoidance: the active
  request is clamped just under the ~200 deg fault angle (request held, no chatter) at all speeds,
  and only once the measured wheel reaches the limit is the request dropped to track measured."""

  LOW_SPEED = 2.0   # m/s
  HIGH_SPEED = 8.0  # m/s (well above the old 10 mph gate; the clamp is speed-independent)

  def setUp(self):
    self.CP = CarInterface.get_non_essential_params(CAR.SUBARU_ASCENT_2023)
    self.CP_SP = structs.CarParamsSP()
    self._reset_controller()

  def _reset_controller(self):
    self.cc = CarController(DBC[self.CP.carFingerprint], self.CP, self.CP_SP)
    # decode the angle command the controller transmits
    self.parser = CANParser(DBC[self.CP.carFingerprint][Bus.pt], [("ES_LKAS_ANGLE", 0)], CanBus.main)

  def _update(self, desired=150., measured=150., lat_active=True, v_ego=2.0, driver_torque=0., directional_override=True,
              torque_blend=False, ease_back=True, returning_to_center=False):
    """Run one steering frame and return the decoded (LKAS_Output, LKAS_Request)."""
    CC = structs.CarControl()
    CC.enabled = lat_active
    CC.latActive = lat_active
    CC.longActive = False
    CC.actuators.steeringAngleDeg = desired

    CC_SP = structs.CarControlSP()
    CC_SP.subaruDirectionalSteerOverride = directional_override
    CC_SP.subaruOverrideTorqueBlend = torque_blend
    CC_SP.subaruOverrideEaseBack = ease_back and not torque_blend
    CC_SP.subaruReturnToCenterActive = returning_to_center

    CS = structs.CarState()
    CS.steeringAngleDeg = measured
    CS.vEgoRaw = v_ego
    CS.steeringTorque = driver_torque

    class _CS:
      out = CS
    # Steer-only frame (frame % STEER_STEP == 0, frame % 10 != 0): only ES_LKAS_ANGLE is emitted.
    self.cc.frame = 2
    _, can_sends = self.cc.update(CC.as_reader(), CC_SP, _CS(), 0)

    self.parser.update([0, can_sends])
    vl = self.parser.vl["ES_LKAS_ANGLE"]
    return vl["LKAS_Output"], vl["LKAS_Request"]

  def test_active_request_clamped_below_fault_angle(self):
    # a large desired is clamped under the fault angle with the request held
    for sign in (-1, 1):
      self._reset_controller()
      self.cc.apply_steer_last = sign * LKAS_ANGLE_MAX_ACTIVE
      output, request = self._update(desired=sign * 300., measured=sign * 150., v_ego=self.LOW_SPEED)
      assert request == 1
      assert not self.cc.lkas_angle_yield
      self.assertAlmostEqual(output, sign * LKAS_ANGLE_MAX_ACTIVE, delta=0.05)

  def test_no_request_chatter_through_boundary(self):
    # the request stays set the whole way up to the limit (active command pinned at the clamp), then
    # drops exactly once when the measured wheel reaches it — no sawtooth/chatter
    self.cc.apply_steer_last = LKAS_ANGLE_MAX_ACTIVE
    measured = 150.
    toggles = 0
    prev_req = 1
    yielded_at = None
    for _ in range(60):
      output, request = self._update(desired=300., measured=measured, v_ego=self.LOW_SPEED)
      if request == 1:
        assert abs(output) <= LKAS_ANGLE_MAX_ACTIVE + 0.05   # active command never exceeds the limit
      if request != prev_req:
        toggles += 1
      if request == 0 and yielded_at is None:
        yielded_at = measured
      prev_req = request
      measured = min(measured + 2., 210.)  # wheel climbs toward and past the limit
    assert toggles == 1
    assert yielded_at is not None
    assert yielded_at >= LKAS_ANGLE_MAX_ACTIVE - 0.05

  def test_yield_when_measured_reaches_limit(self):
    for sign in (-1, 1):
      self._reset_controller()
      measured = sign * LKAS_ANGLE_MAX_ACTIVE
      self.cc.apply_steer_last = measured
      output, request = self._update(desired=sign * 300., measured=measured, v_ego=self.LOW_SPEED)
      assert request == 0
      self.assertAlmostEqual(output, measured, delta=0.05)
      assert self.cc.lkas_angle_yield

  def test_large_measured_angle_yields_immediately(self):
    # Engaging near physical steering lock must not first send an active, mismatched angle.
    output, request = self._update(desired=0., measured=250., v_ego=self.LOW_SPEED)
    assert request == 0
    self.assertAlmostEqual(output, 250., delta=0.05)
    assert self.cc.lkas_angle_yield

  def test_yield_hysteresis(self):
    self.cc.apply_steer_last = LKAS_ANGLE_MAX_ACTIVE
    self._update(desired=300., measured=LKAS_ANGLE_MAX_ACTIVE, v_ego=self.LOW_SPEED)
    assert self.cc.lkas_angle_yield

    # Remaining above the release boundary holds the yield (no chatter).
    _, request = self._update(desired=0., measured=LKAS_ANGLE_YIELD_RELEASE + 5., v_ego=self.LOW_SPEED)
    assert request == 0
    assert self.cc.lkas_angle_yield

    # Dropping below the release boundary resumes active control.
    _, request = self._update(desired=0., measured=LKAS_ANGLE_YIELD_RELEASE - 10., v_ego=self.LOW_SPEED)
    assert request == 1
    assert not self.cc.lkas_angle_yield

  def test_yield_holds_while_model_still_requesting(self):
    # while the model still requests a large angle, the yield holds even if the measured wheel dips
    # below the release boundary (overshoot/exit), so we don't re-engage and jerk the wheel
    self.cc.apply_steer_last = LKAS_ANGLE_MAX_ACTIVE
    self._update(desired=300., measured=LKAS_ANGLE_MAX_ACTIVE, v_ego=self.LOW_SPEED)
    assert self.cc.lkas_angle_yield

    _, request = self._update(desired=300., measured=LKAS_ANGLE_YIELD_RELEASE - 20., v_ego=self.LOW_SPEED)
    assert request == 0
    assert self.cc.lkas_angle_yield

    # only once the model request also eases (turn ending) and the wheel is down do we resume
    _, request = self._update(desired=LKAS_ANGLE_YIELD_RELEASE - 20., measured=LKAS_ANGLE_YIELD_RELEASE - 20.,
                              v_ego=self.LOW_SPEED)
    assert request == 1
    assert not self.cc.lkas_angle_yield

  def test_clamp_applies_at_high_speed(self):
    # the clamp is speed-independent: a large desired well above the old 10 mph gate is still clamped
    self.cc.apply_steer_last = LKAS_ANGLE_MAX_ACTIVE
    output, request = self._update(desired=300., measured=150., v_ego=self.HIGH_SPEED)
    assert request == 1
    self.assertAlmostEqual(output, LKAS_ANGLE_MAX_ACTIVE, delta=0.05)

  def test_inactive_resets_yield(self):
    self.cc.apply_steer_last = LKAS_ANGLE_MAX_ACTIVE
    self._update(desired=300., measured=LKAS_ANGLE_MAX_ACTIVE, v_ego=self.LOW_SPEED)
    assert self.cc.lkas_angle_yield

    _, request = self._update(desired=0., measured=200., lat_active=False)
    assert request == 0
    assert not self.cc.lkas_angle_yield

  def test_inactive_anchors_to_measured_angle(self):
    # when not active, send the measured angle without LKAS_Request, even at a large angle
    output, request = self._update(desired=0., measured=300., lat_active=False)
    assert request == 0
    self.assertAlmostEqual(output, 300., delta=0.05)

  def test_driver_override_drops_request(self):
    # high opposing driver torque drops the active request (anchored to measured) so the driver
    # steers freely - desired is positive (turning right), torque is negative (driver pulling back)
    self.cc.apply_steer_last = 150.
    output, request = self._update(desired=250., measured=150., driver_torque=-(STEER_OVERRIDE_TORQUE_HIGH + 20.))
    assert request == 0
    assert self.cc.driver_override
    self.assertAlmostEqual(output, 150., delta=0.05)

    # hysteresis: torque between the thresholds keeps the override engaged
    _, request = self._update(desired=250., measured=150.,
                              driver_torque=-((STEER_OVERRIDE_TORQUE_HIGH + STEER_OVERRIDE_TORQUE_LOW) // 2))
    assert request == 0
    assert self.cc.driver_override

    # once torque is released, active control resumes
    _, request = self._update(desired=250., measured=150., driver_torque=-(STEER_OVERRIDE_TORQUE_LOW - 20.))
    assert request == 1
    assert not self.cc.driver_override

  def test_directional_override_ignores_same_direction_torque(self):
    # with directional override on (default), high torque in the SAME direction as the commanded
    # angle (helping the turn) must not drop the request
    _, request = self._update(desired=250., measured=150., driver_torque=STEER_OVERRIDE_TORQUE_HIGH + 50.,
                              directional_override=True)
    assert request == 1
    assert not self.cc.driver_override

  def test_directional_override_disabled_is_magnitude_only(self):
    # with the toggle off, same-direction high torque still drops the request (legacy behavior)
    output, request = self._update(desired=250., measured=150., driver_torque=STEER_OVERRIDE_TORQUE_HIGH + 50.,
                                   directional_override=False)
    assert request == 0
    assert self.cc.driver_override
    self.assertAlmostEqual(output, 150., delta=0.05)

  def test_directional_override_near_zero_angle_falls_back_to_magnitude(self):
    # commanded angle near straight-ahead: direction is unreliable, so any high torque overrides
    output, request = self._update(desired=2., measured=0., driver_torque=STEER_OVERRIDE_TORQUE_HIGH + 50.,
                                   directional_override=True)
    assert request == 0
    assert self.cc.driver_override

  def test_directional_override_unwind_assist_not_misclassified(self):
    # model is unwinding (desired=100 < measured=150, both positive - reducing the turn) and the
    # driver helps by pushing toward center (negative torque, matching the requested motion toward
    # desired) - even though desired_angle itself is still positive, comparing against the requested
    # motion (desired - measured) rather than raw desired_angle must not misclassify this as opposing
    _, request = self._update(desired=100., measured=150., driver_torque=-(STEER_OVERRIDE_TORQUE_HIGH + 50.),
                              directional_override=True)
    assert request == 1
    assert not self.cc.driver_override

  def test_directional_override_clears_on_direction_flip_without_dropping_below_low(self):
    # latch an opposing override
    self._update(desired=250., measured=150., driver_torque=-(STEER_OVERRIDE_TORQUE_HIGH + 50.),
                 directional_override=True)
    assert self.cc.driver_override

    # torque flips to assisting (same direction as the requested motion) while staying well above
    # _LOW - override must clear immediately, not wait for magnitude to fall below 60
    _, request = self._update(desired=250., measured=150., driver_torque=STEER_OVERRIDE_TORQUE_HIGH + 50.,
                              directional_override=True)
    assert request == 1
    assert not self.cc.driver_override

  def test_magnitude_only_stays_latched_through_direction_flip(self):
    # with the toggle off, a direction flip at sustained high torque must NOT clear the override -
    # legacy magnitude-only hysteresis is unaffected by the directional exit path
    self._update(desired=250., measured=150., driver_torque=-(STEER_OVERRIDE_TORQUE_HIGH + 50.),
                 directional_override=False)
    assert self.cc.driver_override

    _, request = self._update(desired=250., measured=150., driver_torque=STEER_OVERRIDE_TORQUE_HIGH + 50.,
                              directional_override=False)
    assert self.cc.driver_override
    assert request == 0

  def test_yield_resets_on_driver_override(self):
    # engage the angle yield at the limit
    self.cc.apply_steer_last = LKAS_ANGLE_MAX_ACTIVE
    self._update(desired=300., measured=LKAS_ANGLE_MAX_ACTIVE, v_ego=self.LOW_SPEED)
    assert self.cc.lkas_angle_yield

    # driver overrides (opposing torque) while the model still wants the turn and the wheel is still
    # high - this clears the yield (override counts as not lat_active), by design: confirms LKAS
    # strength to the driver
    self._update(desired=300., measured=184., driver_torque=-(STEER_OVERRIDE_TORQUE_HIGH + 50.), v_ego=self.LOW_SPEED)
    assert not self.cc.lkas_angle_yield

    # once the driver releases, active control resumes at once (request set) rather than continuing to
    # track the measured wheel, but eases toward the clamped desired angle instead of snapping back
    output, request = self._update(desired=300., measured=184., driver_torque=0., v_ego=self.LOW_SPEED)
    assert request == 1
    assert output >= 184.
    for _ in range(EASE_FRAMES):
      output, request = self._update(desired=300., measured=184., driver_torque=0., v_ego=self.LOW_SPEED)
    assert request == 1
    self.assertAlmostEqual(output, LKAS_ANGLE_MAX_ACTIVE, delta=0.05)

  def _override_then_release(self, v_ego, desired, measured, frames):
    self.cc.apply_steer_last = measured
    self._update(desired=desired, measured=measured, driver_torque=-(STEER_OVERRIDE_TORQUE_HIGH + 50.), v_ego=v_ego)
    assert self.cc.driver_override
    return [self._update(desired=desired, measured=measured, driver_torque=0., v_ego=v_ego) for _ in range(frames)]

  def test_ease_back_after_override_is_gradual(self):
    # highway speed, model wants 10 deg more than where the driver let go
    frames = self._override_then_release(25., desired=20., measured=10., frames=EASE_FRAMES + 10)
    outputs = [o for o, r in frames]
    assert all(r == 1 for o, r in frames)
    # the first tenth of a second moves far less than the 0.8 deg/frame rate limit allows (old snap-back
    # covered ~4.8 deg by now)
    assert outputs[5] - 10. < 1.0
    # monotonic, and arrives at the model angle about a second later
    assert all(b >= a - 0.01 for a, b in zip(outputs, outputs[1:], strict=False))
    self.assertAlmostEqual(outputs[-1], 20., delta=0.05)

  def test_ease_back_frames_pass_panda(self):
    for v_ego in (2., 10., 25.):
      frames = self._override_then_release(v_ego, desired=60., measured=10., frames=EASE_FRAMES)
      panda_last = 10.
      for output, request in frames:
        assert not panda_angle_check(output, panda_last, v_ego, bool(request), 10.)
        panda_last = output

  def test_torque_blend_moderate_torque_keeps_request_and_softens(self):
    # torque between the blend thresholds: request stays set, command sits between wheel and model
    self.cc.apply_steer_last = 10.
    for _ in range(100):
      output, request = self._update(desired=20., measured=10., driver_torque=-80., v_ego=25., torque_blend=True)
    assert request == 1
    assert not self.cc.driver_override
    assert 10. < output < 20.

  def test_torque_blend_hands_over_and_back(self):
    self.cc.apply_steer_last = 10.
    frames = [self._update(desired=20., measured=10., driver_torque=-200., v_ego=25., torque_blend=True) for _ in range(60)]
    assert frames[0][1] == 0  # hard override bypasses filtering
    assert frames[-1][1] == 0  # sustained hard push hands control over
    assert self.cc.driver_override
    self.assertAlmostEqual(frames[-1][0], 10., delta=0.05)

    frames = [self._update(desired=20., measured=10., driver_torque=0., v_ego=25., torque_blend=True) for _ in range(EASE_FRAMES + 40)]
    outputs = [o for o, r in frames]
    first_active = next(i for i, (o, r) in enumerate(frames) if r == 1)
    assert outputs[first_active] - 10. < 0.25
    assert frames[-1][1] == 1
    self.assertAlmostEqual(outputs[-1], 20., delta=0.05)

  @parameterized("torque, sign", [(t, s) for t in (100., 101., 140., 150., 200.) for s in (-1, 1)])
  def test_torque_blend_hard_override_is_immediate(self, torque, sign):
    self.cc.apply_steer_last = sign * 20.
    output, request = self._update(desired=sign * 20., measured=sign * 10., driver_torque=-sign * torque,
                                   v_ego=25., torque_blend=True)
    assert not request
    self.assertAlmostEqual(output, sign * 10.)
    assert not self._update(desired=sign * 20., measured=sign * 10., driver_torque=-sign * 80., torque_blend=True)[1]

  @parameterized("blend", [False, True])
  def test_return_to_center_without_hard_override(self, blend):
    self._update(desired=20., measured=20., lat_active=False, returning_to_center=True, torque_blend=blend)
    output, request = self._update(desired=29., measured=19., v_ego=10., torque_blend=blend)
    assert request
    self.assertAlmostEqual(output, 19., delta=0.05)
    assert not panda_angle_check(output, 20., 10., True, 19.)

  def test_original_override_release(self):
    self._update(desired=20., measured=10., driver_torque=-150., ease_back=False)
    output, request = self._update(desired=20., measured=10., v_ego=25., ease_back=False)
    assert request
    self.assertAlmostEqual(output, 10.8)

  def test_torque_blend_ignores_helping_torque(self):
    output, request = self._update(desired=250., measured=150., driver_torque=STEER_OVERRIDE_TORQUE_HIGH + 100.,
                                   torque_blend=True)
    assert request == 1
    assert not self.cc.driver_override


def panda_angle_check(desired_deg, desired_last_deg, v_ego, active, measured_deg):
  """Port of panda's steer_angle_cmd_checks() rate/bound logic for Subaru (angle_deg_to_can=100).
  Returns True on violation (frame would be blocked). Mirrors opendbc/safety/lateral.h including the
  CAN quantization of desired_angle_last, the -1 m/s speed fudge, and the +1 unit margin."""
  import numpy as np
  limits = CarControllerParams.ANGLE_LIMITS
  to_can = 100.
  desired = round(desired_deg * to_can)
  desired_last = round(desired_last_deg * to_can)
  if active:
    fudged_speed = v_ego - 1.
    delta_up = int(np.interp(fudged_speed, limits.ANGLE_RATE_LIMIT_UP[0], limits.ANGLE_RATE_LIMIT_UP[1]) * to_can + 1.)
    delta_down = int(np.interp(fudged_speed, limits.ANGLE_RATE_LIMIT_DOWN[0], limits.ANGLE_RATE_LIMIT_DOWN[1]) * to_can + 1.)
    highest = desired_last + (delta_up if desired_last > 0 else delta_down)
    lowest = desired_last - (delta_down if desired_last >= 0 else delta_up)
    return desired > highest or desired < lowest
  max_angle = limits.STEER_ANGLE_MAX * to_can
  meas = round(measured_deg * to_can)
  return desired > min(max(meas, -max_angle), max_angle) + 1 or desired < min(max(meas, -max_angle), max_angle) - 1


class TestSubaruPandaRateSync(unittest.TestCase):
  """Regression tests for the 2026-07-04 highway EPS fault: re-engaging from a last command that
  quantized to exactly 0 on CAN emitted a wind-up-rate first frame (0.8 deg) that panda's at-zero
  down-rate bound (0.4 deg) rejected; panda then re-anchored to measured while the controller kept
  ramping, blocking every subsequent frame until the EPS lost its heartbeat and latched Steer_Error_1."""

  HWY_SPEED = 26.8  # m/s, from the fault log

  def setUp(self):
    self.CP = CarInterface.get_non_essential_params(CAR.SUBARU_ASCENT_2023)
    self.CP_SP = structs.CarParamsSP()
    self.cc = CarController(DBC[self.CP.carFingerprint], self.CP, self.CP_SP)
    self.parser = CANParser(DBC[self.CP.carFingerprint][Bus.pt], [("ES_LKAS_ANGLE", 0)], CanBus.main)

  def _update(self, desired, measured, lat_active=True, v_ego=26.8, driver_torque=0.):
    CC = structs.CarControl()
    CC.enabled = lat_active
    CC.latActive = lat_active
    CC.actuators.steeringAngleDeg = desired

    CC_SP = structs.CarControlSP()
    CC_SP.subaruDirectionalSteerOverride = True

    CS = structs.CarState()
    CS.steeringAngleDeg = measured
    CS.vEgoRaw = v_ego
    CS.steeringTorque = driver_torque

    class _CS:
      out = CS
    self.cc.frame = 2
    _, can_sends = self.cc.update(CC.as_reader(), CC_SP, _CS(), 0)
    self.parser.update([0, can_sends])
    vl = self.parser.vl["ES_LKAS_ANGLE"]
    return vl["LKAS_Output"], vl["LKAS_Request"]

  def test_reengage_from_zero_respects_panda_down_rate(self):
    # exact fault scenario: inactive command tracked measured to exactly 0.00, then re-engage with the
    # model wanting 1.34 deg at 26.8 m/s. First active frame must stay within panda's at-zero
    # allowance (down rate, 0.4 deg), not the 0.8 deg wind-up rate that got blocked on-road.
    self.cc.apply_steer_last = 0.0
    output, request = self._update(desired=1.34, measured=0.0)
    assert request == 1
    assert abs(output) <= 0.4 + 1e-6
    assert not panda_angle_check(output, 0.0, self.HWY_SPEED, True, 0.0)

  def test_reengagement_ramp_never_blocked(self):
    # replay the full fault sequence against the panda-check port: re-engage from 0 and ramp toward a
    # distant model desired. Every active frame must pass panda's check (desired_last advances only
    # when a frame passes, matching panda's re-anchor-on-violation behavior making any single
    # violation self-sustaining).
    self.cc.apply_steer_last = 0.0
    panda_last = 0.0
    for _ in range(50):
      output, request = self._update(desired=10., measured=0.05)
      assert request == 1
      assert not panda_angle_check(output, panda_last, self.HWY_SPEED, True, 0.05)
      panda_last = output

  def test_reengage_crossing_zero_respects_panda_down_rate(self):
    # same corner from the negative side: last command quantizes to 0 from below, model wants negative
    self.cc.apply_steer_last = -0.004  # rounds to 0 on CAN, panda's reference is 0
    output, request = self._update(desired=-1.34, measured=0.0)
    assert request == 1
    assert not panda_angle_check(output, 0.0, self.HWY_SPEED, True, 0.0)

  def test_low_speed_unaffected(self):
    # below ~15 m/s the up/down rates converge, so re-engagement authority is not reduced
    self.cc.apply_steer_last = 0.0
    output, request = self._update(desired=10., measured=0.0, v_ego=2.0)
    assert request == 1
    assert output > 3.  # near the ~4.4 deg/frame low-speed rate, not crippled by the fix
    assert not panda_angle_check(output, 0.0, 2.0, True, 0.0)

  def test_inactive_full_lock_heartbeat_not_blocked(self):
    # wheel physically past STEER_ANGLE_MAX while inactive: heartbeat must clamp so panda's
    # inactive bound (clamped measured +/- 1 unit) doesn't block it
    output, request = self._update(desired=0., measured=560., lat_active=False)
    assert request == 0
    self.assertAlmostEqual(output, CarControllerParams.ANGLE_LIMITS.STEER_ANGLE_MAX, delta=0.05)
    assert not panda_angle_check(output, 560., self.HWY_SPEED, False, 560.)


class TestSubaruParams(unittest.TestCase):
  @parameterized("candidate", [CAR.SUBARU_ASCENT_2023, CAR.SUBARU_OUTBACK_2023, CAR.SUBARU_FORESTER_2022])
  def test_angle_lateral_support(self, candidate):
    cp = CarInterface.get_non_essential_params(candidate)
    CarInterface.get_non_essential_params_sp(cp, candidate)
    assert cp.dashcamOnly == (candidate != CAR.SUBARU_ASCENT_2023)
    assert cp.steerControlType == structs.CarParams.SteerControlType.angle
    flags = SubaruSafetyFlags.GEN2 if candidate != CAR.SUBARU_FORESTER_2022 else 0
    if candidate == CAR.SUBARU_ASCENT_2023:
      flags |= SubaruSafetyFlags.LKAS_ANGLE
    assert cp.safetyConfigs[0].safetyParam == flags
    assert not cp.openpilotLongitudinalControl
    assert not cp.alphaLongitudinalAvailable
    if candidate == CAR.SUBARU_ASCENT_2023:
      assert not cp.autoResumeSng

  def test_ascent_steer_actuator_delays(self):
    self.assertAlmostEqual(CarInterface.get_non_essential_params(CAR.SUBARU_ASCENT).steerActuatorDelay, 0.3)
    self.assertAlmostEqual(CarInterface.get_non_essential_params(CAR.SUBARU_ASCENT_2023).steerActuatorDelay, 0.1)


class TestSubaruEyesightSoftDisableSignal(unittest.TestCase):
  @staticmethod
  def _send_dash_status(soft_disable):
    CP = CarInterface.get_non_essential_params(CAR.SUBARU_ASCENT_2023)
    CI = CarInterface(CP, structs.CarParamsSP())
    CI.update([])  # CarState's first update lazily registers the DBC messages it reads.

    packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])
    address, dat, source = packer.make_can_msg("ES_DashStatus", CanBus.camera,
                                               {"Cruise_On": 1, "Cruise_Soft_Disable": soft_disable, "COUNTER": 1})
    return CI, CI.update([(1_000_000_000, [CanData(address, dat, source)])])[1]

  def test_soft_disable_is_reported(self):
    CI, CS_SP = self._send_dash_status(1)

    assert CS_SP.subaruEyesightSoftDisable
    # Cruise_On is still reported as-is; only MADS engagement reacts to the soft disable
    assert CI.CS.out.cruiseState.available

  def test_healthy_eyesight_clears_the_flag(self):
    CI, CS_SP = self._send_dash_status(0)

    assert not CS_SP.subaruEyesightSoftDisable
    assert CI.CS.out.cruiseState.available


class TestAscentParkingBrake(unittest.TestCase):
  def test_ascent_parking_brake_readback(self):
    CP = CarInterface.get_non_essential_params(CAR.SUBARU_ASCENT_2023)
    CI = CarInterface(CP, structs.CarParamsSP())
    CI.update([])  # Register the CAN signals read by CarState
    packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])
    for counter, engaged in enumerate((True, False), start=1):
      msg = packer.make_can_msg("Brake_Status_2", CanBus.main, {"Parking_Brake": engaged, "COUNTER": counter})
      CI.update([(counter * 100_000_000, [CanData(*msg)])])
      assert CI.CS.out.parkingBrake == engaged
