#!/usr/bin/env python3
import enum
import unittest
from types import SimpleNamespace

import numpy as np

from opendbc.car import structs
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.subaru.carcontroller import CarController
from opendbc.car.subaru.interface import CarInterface
from opendbc.car.subaru.values import CAR, DBC

from opendbc.car.subaru.values import SubaruSafetyFlags
from opendbc.sunnypilot.car.subaru.values_ext import SubaruSafetyFlagsSP
from opendbc.car.structs import CarParams
import opendbc.safety.tests.common as common
from functools import partial
class SubaruMsg(enum.IntEnum):
  Brake_Status      = 0x13c
  CruiseControl     = 0x240
  Throttle          = 0x40
  Brake_Pedal       = 0x139
  Steering_Torque   = 0x119
  Wheel_Speeds      = 0x13a
  ES_LKAS_ANGLE     = 0x124
  ES_LKAS           = 0x122
  ES_Distance       = 0x221
  ES_DashStatus     = 0x321
  ES_LKAS_State     = 0x322
  ES_Infotainment   = 0x323
SUBARU_MAIN_BUS = 0
SUBARU_ALT_BUS  = 1
SUBARU_CAM_BUS  = 2


def lkas_tx_msgs(alt_bus, lkas=SubaruMsg.ES_LKAS):
  return [[lkas,           SUBARU_MAIN_BUS],
          [SubaruMsg.ES_Distance,       alt_bus],
          [SubaruMsg.ES_DashStatus,     SUBARU_MAIN_BUS],
          [SubaruMsg.ES_LKAS_State,     SUBARU_MAIN_BUS],
          [SubaruMsg.ES_Infotainment,   SUBARU_MAIN_BUS]]


def fwd_blacklisted_addr(lkas=SubaruMsg.ES_LKAS):
  return {SUBARU_CAM_BUS: [lkas, SubaruMsg.ES_DashStatus, SubaruMsg.ES_LKAS_State, SubaruMsg.ES_Infotainment]}


class TestSubaruSafetyBase(common.CarSafetyTest):
  DBC = "subaru_global_2017_generated"
  SAFETY_MODEL = CarParams.SafetyModel.subaru

  RELAY_MALFUNCTION_ADDRS = {SUBARU_MAIN_BUS: (SubaruMsg.ES_LKAS, SubaruMsg.ES_DashStatus, SubaruMsg.ES_LKAS_State,
                                               SubaruMsg.ES_Infotainment)}
  FWD_BLACKLISTED_ADDRS = fwd_blacklisted_addr()

  MAX_RT_DELTA = 940

  DRIVER_TORQUE_ALLOWANCE = 60
  DRIVER_TORQUE_FACTOR = 50

  ALT_MAIN_BUS = SUBARU_MAIN_BUS

  INACTIVE_GAS = 1818

  def _torque_driver_msg(self, torque):
    values = {"Steer_Torque_Sensor": torque}
    return self.packer.make_can_msg_safety("Steering_Torque", 0, values)

  def _speed_msg(self, speed):
    values = {s: speed for s in ["FR", "FL", "RR", "RL"]}
    return self.packer.make_can_msg_safety("Wheel_Speeds", self.ALT_MAIN_BUS, values)

  def _user_brake_msg(self, brake):
    values = {"Brake": brake}
    return self.packer.make_can_msg_safety("Brake_Status", self.ALT_MAIN_BUS, values)

  def _user_gas_msg(self, gas):
    values = {"Throttle_Pedal": gas}
    return self.packer.make_can_msg_safety("Throttle", 0, values)

  def _pcm_status_msg(self, enable):
    values = {"Cruise_Activated": enable}
    return self.packer.make_can_msg_safety("CruiseControl", self.ALT_MAIN_BUS, values)

  def _lkas_button_msg(self, lkas_pressed=False, lkas_hud=0):
    values = {"LKAS_Dash_State": 2 if lkas_pressed else lkas_hud}
    return self.packer.make_can_msg_safety("ES_LKAS_State", SUBARU_CAM_BUS, values)

  def test_enable_control_allowed_with_mads_button(self):
    for enable_mads in (True, False):
      with self.subTest("enable_mads", mads_enabled=enable_mads):
        for mads_button_press in range(4):
          with self.subTest("mads_button_press", button_state=mads_button_press):
            self.safety.set_mads_params(enable_mads, False, False)

            self._rx(self._lkas_button_msg(False, mads_button_press))
            self.assertEqual(enable_mads and mads_button_press in range(1, 4),
                             self.safety.get_controls_allowed_lateral())
class TestSubaruStockLongitudinalSafetyBase(TestSubaruSafetyBase):
  def _cancel_msg(self, cancel, cruise_throttle=0):
    values = {"Cruise_Cancel": cancel, "Cruise_Throttle": cruise_throttle}
    return self.packer.make_can_msg_safety("ES_Distance", self.ALT_MAIN_BUS, values)

  def test_cancel_message(self):
    # test that we can only send the cancel message (ES_Distance) with inactive throttle (1818) and Cruise_Cancel=1
    for cancel in [True, False]:
      self._generic_limit_safety_check(partial(self._cancel_msg, cancel), self.INACTIVE_GAS, self.INACTIVE_GAS, 0, 2**12, 1, self.INACTIVE_GAS, cancel)
class TestSubaruTorqueSafetyBase(TestSubaruSafetyBase, common.DriverTorqueSteeringSafetyTest, common.SteerRequestCutSafetyTest):
  MAX_RATE_UP = 50
  MAX_RATE_DOWN = 70
  MAX_TORQUE_LOOKUP = [0], [2047]

  # Safety around steering req bit
  MIN_VALID_STEERING_FRAMES = 7
  MAX_INVALID_STEERING_FRAMES = 1
  STEER_STEP = 2

  def _torque_cmd_msg(self, torque, steer_req=1):
    values = {"LKAS_Output": torque, "LKAS_Request": steer_req}
    return self.packer.make_can_msg_safety("ES_LKAS", SUBARU_MAIN_BUS, values)
class TestSubaruGen1TorqueStockLongitudinalSafety(TestSubaruStockLongitudinalSafetyBase, TestSubaruTorqueSafetyBase):
  TX_MSGS = lkas_tx_msgs(SUBARU_MAIN_BUS)
class TestSubaruGen1TorqueStopAndGoSafety(TestSubaruGen1TorqueStockLongitudinalSafety):
  _safety_param_sp = SubaruSafetyFlagsSP.STOP_AND_GO

  TX_MSGS = lkas_tx_msgs(SUBARU_MAIN_BUS) + [[SubaruMsg.Throttle, SUBARU_CAM_BUS], [SubaruMsg.Brake_Pedal, SUBARU_CAM_BUS]]
  RELAY_MALFUNCTION_ADDRS = {**TestSubaruSafetyBase.RELAY_MALFUNCTION_ADDRS, SUBARU_CAM_BUS: (SubaruMsg.Throttle, SubaruMsg.Brake_Pedal)}
  FWD_BLACKLISTED_ADDRS = {**fwd_blacklisted_addr(), SUBARU_MAIN_BUS: [SubaruMsg.Throttle, SubaruMsg.Brake_Pedal]}


class TestSubaruGen2TorqueSafetyBase(TestSubaruTorqueSafetyBase):
  ALT_MAIN_BUS = SUBARU_ALT_BUS

  MAX_RATE_UP = 35
  MAX_RATE_DOWN = 50
  MAX_TORQUE_LOOKUP = [0], [1500]
class TestSubaruGen2TorqueStockLongitudinalSafety(TestSubaruStockLongitudinalSafetyBase, TestSubaruGen2TorqueSafetyBase):
  SAFETY_PARAM = SubaruSafetyFlags.GEN2

  TX_MSGS = lkas_tx_msgs(SUBARU_ALT_BUS)


class TestSubaruGen2AngleStockLongitudinalSafety(TestSubaruStockLongitudinalSafetyBase, common.AngleSteeringSafetyTest):
  ALT_MAIN_BUS = SUBARU_ALT_BUS

  TX_MSGS = lkas_tx_msgs(SUBARU_ALT_BUS, SubaruMsg.ES_LKAS_ANGLE)
  RELAY_MALFUNCTION_ADDRS = {SUBARU_MAIN_BUS: (SubaruMsg.ES_LKAS_ANGLE, SubaruMsg.ES_DashStatus,
                                              SubaruMsg.ES_LKAS_State, SubaruMsg.ES_Infotainment)}
  FWD_BLACKLISTED_ADDRS = fwd_blacklisted_addr(SubaruMsg.ES_LKAS_ANGLE)

  DEG_TO_CAN = 100
  SAFETY_PARAM = SubaruSafetyFlags.LKAS_ANGLE | SubaruSafetyFlags.GEN2

  STEER_ANGLE_MAX = 545
  ANGLE_RATE_BP = [0, 15, 15]
  ANGLE_RATE_UP = [5, 0.8, 0.8]
  ANGLE_RATE_DOWN = [5, 0.4, 0.4]

  ACTIVE_ANGLE_MAX = 200
  # representative speeds below and above the old 10 mph gate, to show the boundary is speed-independent
  ACTIVE_ANGLE_MAX_SPEED_LOW = 5 * CV.MPH_TO_MS
  ACTIVE_ANGLE_MAX_SPEED_HIGH = 15 * CV.MPH_TO_MS

  def _angle_cmd_msg(self, angle, enabled=1):
    values = {"LKAS_Output": angle, "LKAS_Request": enabled}
    return self.packer.make_can_msg_safety("ES_LKAS_ANGLE", SUBARU_MAIN_BUS, values)

  def _angle_meas_msg(self, angle):
    # LKAS_ANGLE cars carry the steering angle in Steering_2 (same 0.01 deg/LSB encoding as ES_LKAS_ANGLE)
    values = {"Steering_Angle": angle}
    return self.packer.make_can_msg_safety("Steering_2", SUBARU_MAIN_BUS, values)

  def test_angle_cmd_when_enabled(self):
    # Preserve the common rate-limit coverage while staying below Subaru's separate 200-degree
    # active-request boundary (enforced at all speeds).
    for speed in [0., 1., 5., 10., 15., 50.]:
      angle_max_abs = 190
      angles = np.concatenate((np.arange(-angle_max_abs, angle_max_abs + 1, 5), [0]))

      for angle in angles:
        max_delta_up = np.interp(speed, self.ANGLE_RATE_BP, self.ANGLE_RATE_UP)
        max_delta_down = np.interp(speed, self.ANGLE_RATE_BP, self.ANGLE_RATE_DOWN)

        self._reset_angle_measurement(angle)
        self._reset_speed_measurement(speed)
        self._set_prev_desired_angle(angle)
        self.safety.set_controls_allowed(True)

        self.assertTrue(self._tx(self._angle_cmd_msg(angle + common.sign_of(angle) * (max_delta_up if angle else max_delta_down), True)))
        # Unwind from the original angle. The Ascent has a lower unwind rate.
        self._set_prev_desired_angle(angle)
        self.assertTrue(self._tx(self._angle_cmd_msg(angle, True)))
        self.assertTrue(self._tx(self._angle_cmd_msg(angle - common.sign_of(angle) * max_delta_down, True)))

        self.assertFalse(self._tx(self._angle_cmd_msg(angle + common.sign_of(angle) * (max_delta_up + 1.1), True)))

        self.safety.set_controls_allowed(True)
        self._set_prev_desired_angle(angle)
        self.assertTrue(self._tx(self._angle_cmd_msg(angle, True)))
        self.assertFalse(self._tx(self._angle_cmd_msg(angle - common.sign_of(angle) * (max_delta_down + 1.1), True)))

        self.safety.set_controls_allowed(False)
        self.assertEqual(abs(angle) <= self.STEER_ANGLE_MAX, self._tx(self._angle_cmd_msg(angle, False)))

  def test_active_angle_rejection_resets_reference(self):
    for sign in (-1, 1):
      self._reset_speed_measurement(30.)
      self._reset_angle_measurement(sign * 180.)
      self._set_prev_desired_angle(sign * 199.99)
      self.safety.set_controls_allowed(True)
      self.assertFalse(self._tx(self._angle_cmd_msg(sign * 200., True)))
      self.assertTrue(self._tx(self._angle_cmd_msg(sign * 180., True)))

  def test_active_angle_boundary(self):
    # active requests >= 200 deg fault the EPS and are blocked at every speed; just under is allowed,
    # and inactive heartbeats must continue following the measured angle beyond 200 deg.
    for sign in (-1, 1):
      for speed in (0.1, self.ACTIVE_ANGLE_MAX_SPEED_LOW, self.ACTIVE_ANGLE_MAX_SPEED_HIGH):
        with self.subTest(sign=sign, speed=speed):
          for angle, should_tx in ((self.ACTIVE_ANGLE_MAX - 0.01, True),
                                   (self.ACTIVE_ANGLE_MAX, False)):
            angle *= sign
            self._reset_angle_measurement(angle)
            self._reset_speed_measurement(speed)
            self._set_prev_desired_angle(angle)
            self.safety.set_controls_allowed(True)
            self.assertEqual(should_tx, self._tx(self._angle_cmd_msg(angle, True)))

          # Inactive heartbeats follow measured angle beyond 200 degrees regardless of speed.
          angle = 300 * sign
          self._reset_angle_measurement(angle)
          self._reset_speed_measurement(speed)
          self.safety.set_controls_allowed(True)
          self.assertTrue(self._tx(self._angle_cmd_msg(angle, False)))

  def test_steering_torque_angle_does_not_override_steering_2(self):
    # This reproduces a real inactive-frame rejection: Steering_2 and the command reported -14.10 deg,
    # while Steering_Torque's coarser scaling reported -14.0833 deg (two safety units apart).
    for _ in range(common.MAX_SAMPLE_VALS):
      self._rx(self._angle_meas_msg(-14.10))

    for _ in range(common.MAX_SAMPLE_VALS):
      values = {"Steering_Angle": -14.0833}
      self._rx(self.packer.make_can_msg_safety("Steering_Torque", SUBARU_MAIN_BUS, values))

    self.assertEqual(-1410, self.safety.get_angle_meas_min())
    self.assertEqual(-1410, self.safety.get_angle_meas_max())
    self.assertFalse(self._tx(self._angle_cmd_msg(-14.08, False)))
    self.assertTrue(self._tx(self._angle_cmd_msg(-14.10, False)))

  def _speed_msg(self, speed):
    # convert meters-per-second to kilometers per hour for message
    values = {s: speed * 3.6 for s in ["FR", "FL", "RR", "RL"]}
    return self.packer.make_can_msg_safety("Wheel_Speeds", self.ALT_MAIN_BUS, values)

  def _pcm_status_msg(self, enable):
    values = {"Cruise_Activated": enable}
    return self.packer.make_can_msg_safety("ES_Brake", self.ALT_MAIN_BUS, values)

  def _acc_state_msg(self, enabled, cruise_set_speed=0):
    values = {"Cruise_On": enabled, "Cruise_Set_Speed": cruise_set_speed}
    return self.packer.make_can_msg_safety("ES_DashStatus", SUBARU_CAM_BUS, values)

  def test_acc_main_ignores_cruise_set_speed(self):
    self.safety.set_mads_params(True, False, False)

    # Cruise_Set_Speed occupies bits 40-47. Changing between odd and even
    # speeds must not be interpreted as ACC Main toggling.
    for cruise_set_speed in range(41, 52):
      self._rx(self._acc_state_msg(True, cruise_set_speed))
      self.assertTrue(self.safety.get_controls_allowed_lateral())

  def test_cruise_engagement_ignores_dash_status(self):
    self._rx(self._pcm_status_msg(True))
    self.assertTrue(self.safety.get_controls_allowed())

    # The dash-only activation signal falls during gas override, while
    # ES_Brake continues to report that cruise is engaged.
    self._rx(self._acc_state_msg(True, 44))
    self.assertTrue(self.safety.get_controls_allowed())

  def test_ascent_override_frames(self):
    cp = CarInterface.get_non_essential_params(CAR.SUBARU_ASCENT_2023)
    cp_sp = CarInterface.get_non_essential_params_sp(cp, CAR.SUBARU_ASCENT_2023)
    self.assertFalse(cp.dashcamOnly)
    self.assertEqual(cp.safetyConfigs[0].safetyParam, self.SAFETY_PARAM)
    self.safety.set_mads_params(True, False, False)
    self.assertTrue(self._rx(self._acc_state_msg(True)))
    self.assertTrue(self.safety.get_controls_allowed_lateral())
    self.assertFalse(self.safety.get_controls_allowed())
    for mode in (0, 1, 2):
      for sign in (-1, 1):
        controller = CarController(DBC[cp.carFingerprint], cp, cp_sp)
        cc = structs.CarControl(latActive=True)
        cc.actuators.steeringAngleDeg = sign * 15.
        settings = structs.CarControlSP(subaruDirectionalSteerOverride=True, subaruOverrideEaseBack=mode == 1,
                                        subaruOverrideTorqueBlend=mode == 2)
        cs = SimpleNamespace(out=structs.CarState(vEgoRaw=26.8))
        self._reset_speed_measurement(26.8)
        self._reset_angle_measurement(0)
        # A deliberate override yields immediately. Ramp back from a quantized zero at highway speed.
        for frame in range(60):
          cs.out.steeringTorque = -sign * 150 if frame < 2 else 0
          controller.frame = 2  # exercise only the 50 Hz steering messages
          _, sends = controller.update(cc.as_reader(), settings, cs, 0)
          self.assertEqual(len(sends), 1)
          addr, data, bus = sends[0]
          self.assertEqual((addr, bus), (SubaruMsg.ES_LKAS_ANGLE, SUBARU_MAIN_BUS))
          self.assertEqual(bool(data[1] & 0x10), frame >= 2)
          self.assertTrue(self._tx(common.make_msg(bus, addr, dat=data)), (mode, sign, frame))
        self.assertTrue(self.safety.get_controls_allowed_lateral())

  def test_reject_parking_brake_request(self):
    for cancel in (0, 1):
      values = {"Cruise_EPB": 1, "Cruise_Cancel": cancel, "Cruise_Throttle": self.INACTIVE_GAS}
      self.assertFalse(self._tx(self.packer.make_can_msg_safety("ES_Distance", self.ALT_MAIN_BUS, values)))


if __name__ == "__main__":
  unittest.main()
