import unittest

from opendbc.car.subaru.override_release import (EASE_BACK_TIME, STEER_FRAME_DT, TORQUE_BLEND_FULL,
                                                 TORQUE_BLEND_START, OverrideRelease, blend_target, smoothstep)

EASE_FRAMES = round(EASE_BACK_TIME / STEER_FRAME_DT)


def run(r, n, **kwargs):
  args = dict(lat_active=True, overridden=False, driver_torque=0., opposing=True, torque_blend=False)
  args.update(kwargs)
  return [r.update(**args) for _ in range(n)]


class TestBlendTarget(unittest.TestCase):
  def test_endpoints(self):
    assert blend_target(30., 10., 0.) == 10.
    assert blend_target(30., 10., 1.) == 30.

  def test_stays_between_measured_and_desired(self):
    for a in [i / 20 for i in range(21)]:
      t = blend_target(-25., 5., a)
      assert -25. <= t <= 5.

  def test_smoothstep_clamped_and_monotonic(self):
    xs = [i / 50 - 0.5 for i in range(101)]
    ys = [smoothstep(x) for x in xs]
    assert ys[0] == 0. and ys[-1] == 1.
    assert all(b >= a for a, b in zip(ys, ys[1:], strict=False))


class TestEaseBack(unittest.TestCase):
  def test_full_authority_without_override(self):
    r = OverrideRelease()
    assert run(r, 5) == [1.] * 5

  def test_override_drops_authority_at_once(self):
    r = OverrideRelease()
    assert run(r, 1, overridden=True) == [0.]

  def test_ramps_back_over_ease_time(self):
    r = OverrideRelease()
    run(r, 10, overridden=True)
    ramp = run(r, EASE_FRAMES + 5)
    assert all(b >= a for a, b in zip(ramp, ramp[1:], strict=False))
    self.assertAlmostEqual(ramp[0], 1. / EASE_FRAMES)
    self.assertAlmostEqual(ramp[EASE_FRAMES // 2 - 1], 0.5)
    assert ramp[EASE_FRAMES - 2] < 1.
    self.assertAlmostEqual(ramp[EASE_FRAMES - 1], 1.)

  def test_regrab_during_ease_drops_again(self):
    r = OverrideRelease()
    run(r, 3, overridden=True)
    run(r, EASE_FRAMES // 2)
    assert run(r, 1, overridden=True) == [0.]

  def test_inactive_preserves_pending_recovery(self):
    r = OverrideRelease()
    run(r, 3, overridden=True)
    assert run(r, 5, lat_active=False) == [0.] * 5
    self.assertAlmostEqual(run(r, 1)[0], 1. / EASE_FRAMES)


class TestTorqueBlend(unittest.TestCase):
  def test_light_hands_keep_full_authority(self):
    r = OverrideRelease()
    out = run(r, 200, driver_torque=TORQUE_BLEND_START - 5., torque_blend=True)
    assert out[-1] == 1.

  def test_authority_falls_smoothly_with_torque(self):
    levels = []
    for torque in (TORQUE_BLEND_START, 70., 80., 90., TORQUE_BLEND_FULL):
      r = OverrideRelease()
      levels.append(run(r, 100, driver_torque=-torque, torque_blend=True)[-1])
    self.assertAlmostEqual(levels[0], 1., delta=1e-3)
    assert all(b < a for a, b in zip(levels, levels[1:], strict=False))
    self.assertAlmostEqual(levels[-1], 0., delta=0.02)

  def test_no_hard_edge_on_torque_step(self):
    # a sudden torque step changes authority gradually through the filter, never in one frame
    r = OverrideRelease()
    run(r, 50, torque_blend=True)
    out = run(r, 30, driver_torque=90., torque_blend=True)
    steps = [a - b for a, b in zip([1.] + out, out, strict=False)]
    assert max(steps) < 0.5
    self.assertAlmostEqual(out[-1], 0.25, delta=0.02)

  def test_moderate_single_frame_spike_is_filtered(self):
    r = OverrideRelease()
    run(r, 50, torque_blend=True)
    out = run(r, 1, driver_torque=90., torque_blend=True)
    assert out[-1] == 1.

  def test_helping_torque_keeps_authority(self):
    # directional override: torque in the same direction as the requested motion isn't an override
    r = OverrideRelease()
    out = run(r, 100, driver_torque=TORQUE_BLEND_FULL + 50., opposing=False, torque_blend=True)
    assert out[-1] == 1.

  def test_recovers_gradually_after_release(self):
    r = OverrideRelease()
    run(r, 100, overridden=True, torque_blend=True)
    out = run(r, EASE_FRAMES + 40, torque_blend=True)
    assert all(b >= a for a, b in zip(out, out[1:], strict=False))
    assert out[EASE_FRAMES // 2] < 1.
    assert out[-1] == 1.
