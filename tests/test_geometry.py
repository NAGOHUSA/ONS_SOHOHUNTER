import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from hunter import geometry as G

UTC = timezone.utc


def test_julian_day_j2000():
    assert G.julian_day(datetime(2000, 1, 1, 12, tzinfo=UTC)) == pytest.approx(2451545.0)


@pytest.mark.parametrize("when,lon", [
    (datetime(2026, 3, 20, 14, 46, tzinfo=UTC), 0.0),      # March equinox 2026
    (datetime(2026, 6, 21, 8, 25, tzinfo=UTC), 90.0),      # June solstice
    (datetime(2026, 12, 21, 20, 50, tzinfo=UTC), 270.0),   # December solstice
])
def test_sun_longitude_at_equinox_and_solstice(when, lon):
    s = G.sun_state_meeus(when)
    assert ((s.lon_deg - lon + 180) % 360) - 180 == pytest.approx(0.0, abs=0.02)
    assert 0.039 < s.rate_deg_h < 0.0426                    # 0.95-1.02 deg/day


def test_sun_distance_and_radius_seasonal():
    jan, jul = G.sun_state_meeus(datetime(2026, 1, 4, tzinfo=UTC)), G.sun_state_meeus(datetime(2026, 7, 5, tzinfo=UTC))
    assert jan.dist_au < jul.dist_au
    assert 975 < jan.rsun_arcsec < 992 and 950 < jul.rsun_arcsec < 965   # L1 is 1 % closer than Earth


def test_pixel_offset_roundtrip_with_roll():
    cam = G.Camera(56.0, (505.5, 530.2), roll_deg=12.0)
    x, y = cam.offsets_to_pixel(0.01, -0.02)
    xi, eta = cam.pixel_to_offsets(x, y)
    assert float(xi) == pytest.approx(0.01) and float(eta) == pytest.approx(-0.02)


def test_east_is_left_and_north_is_up():
    cam = G.Camera(56.0, (500.0, 500.0))
    sun = G.SunState(100.0, 0.0, 0.99, 0.041)
    x_e, y_e = cam.offsets_to_pixel(*G.ecliptic_to_offsets(101.0, 0.0, sun))   # 1 deg east
    x_n, y_n = cam.offsets_to_pixel(*G.ecliptic_to_offsets(100.0, 1.0, sun))   # 1 deg north
    assert x_e < 500 and y_e == pytest.approx(500.0, abs=1e-6)
    assert y_n < 500 and x_n == pytest.approx(500.0, abs=1e-6)
    assert 500 - x_e == pytest.approx(3600 / 56.0, rel=1e-3)


def test_star_drift_matches_real_frames():
    # Measured on real frames of 2026-12-09: C3 2.723 px/h, C2 12.52 px/h, both along +x.
    sun = G.SunState(256.55, -0.02, 0.9766, 0.042021, "horizons-soho", "j2000")
    vx3, vy3 = G.expected_star_drift(sun, G.Camera(56.0, (505.5, 530.2)))
    vx2, _ = G.expected_star_drift(sun, G.Camera(11.9, (512.5, 518.9)))
    assert vx3 == pytest.approx(2.723, rel=0.02) and abs(vy3) < 1e-9
    assert vx2 == pytest.approx(12.52, rel=0.03)


def test_star_position_matches_real_frame():
    # Antares measured at (947, 827) in the C3 frame of 2026-12-09 04:30 UT.
    sun = G.SunState(256.5510658, -0.0225712, 0.97660764, 0.042021, "horizons-soho", "j2000")
    x, y = G.star_pixel(247.3519, -26.4320, datetime(2026, 12, 9, 4, 30, tzinfo=UTC), sun, G.Camera(56.0, (505.5, 530.2)))
    assert math.hypot(x - 947, y - 827) < 5.0


def test_precession_only_applied_in_of_date_frame():
    t = datetime(2026, 12, 9, tzinfo=UTC)
    cam = G.Camera(56.0, (500.0, 500.0))
    a = G.star_pixel(247.35, -26.43, t, G.SunState(256.5, 0, 0.98, 0.042, frame="j2000"), cam)
    b = G.star_pixel(247.35, -26.43, t, G.SunState(256.5, 0, 0.98, 0.042, frame="date"), cam)
    assert a[0] - b[0] == pytest.approx(G.PRECESSION_DEG_PER_CENTURY * G.centuries_j2000(t) * 3600 / 56.0, rel=0.02)


def test_barker_perihelion_and_energy():
    el = G.Elements(q=0.005, i=144.3, om=7.1, w=84.5)
    assert np.linalg.norm(G.parabolic_position(el, 0.0)) == pytest.approx(0.005, rel=1e-9)
    # parabolic orbit: v^2 = 2 k^2 / r  (AU, days)
    for tau in (-1.0, -0.2, 0.5):
        h = 1e-4
        v = np.linalg.norm(G.parabolic_position(el, tau + h) - G.parabolic_position(el, tau - h)) / (2 * h)
        r = np.linalg.norm(G.parabolic_position(el, tau))
        assert v * v == pytest.approx(2 * G.GAUSS_K ** 2 / r, rel=1e-4)


def test_orbit_inclination_recovered():
    el = G.Elements(q=0.04, i=72.8, om=73.5, w=56.7)
    p1, p2 = G.parabolic_position(el, -0.5), G.parabolic_position(el, 0.7)
    n = np.cross(p1, p2)
    assert math.degrees(math.acos(n[2] / np.linalg.norm(n))) == pytest.approx(72.8, abs=1e-6)


def test_escape_gate_and_gravity_scale():
    cam = G.Camera(56.0, (505.5, 530.2))
    sun = G.SunState(0, 0, 0.99, 0.041)
    v4, v16 = G.escape_speed_px_h(4.0, cam, sun, margin=1.0, observer_kms=0.0), G.escape_speed_px_h(16.0, cam, sun, margin=1.0, observer_kms=0.0)
    assert v4 / v16 == pytest.approx(2.0)                                   # v ~ r^-1/2
    assert v4 == pytest.approx(617.6 / 2 * 3600 / cam.km_per_pixel(0.99))
    assert G.gravity_px_h2(2.0, cam, sun) / G.gravity_px_h2(4.0, cam, sun) == pytest.approx(4.0)


def test_kreutz_come_from_the_south_all_year():
    cam = G.Camera(56.0, (512.0, 512.0))
    groups = {"Kreutz": G.load_groups()["Kreutz"]}
    for month in range(1, 13):
        cors = G.group_corridors(datetime(2026, month, 15, tzinfo=UTC), cam, groups)
        assert cors
        for c in cors:
            inbound = c.tau_days < -0.3
            assert inbound.any()
            assert np.mean(c.xy[inbound, 1] > 512.0) > 0.9, f"month {month}: Kreutz inbound leg should be below Sun centre"


@pytest.mark.parametrize("case", json.loads((Path(__file__).parent / "horizons_group_cases.json").read_text()),
                         ids=lambda c: f"{c['des']}-{c['inst']}")
def test_group_match_against_jpl_horizons(case):
    """Positions/velocities from JPL Horizons (observer = SOHO) for real group
    members must be attributed to the right group by our own propagation."""
    scale, ctr = (56.0, (505.5, 530.2)) if case["inst"] == "C3" else (11.9, (512.5, 518.9))
    cam = G.Camera(scale, ctr)
    t = datetime.fromisoformat(case["t"])
    sigma = 0.9 * G.sun_state_meeus(t).rsun_arcsec / scale
    m = G.match_corridors(case["x"], case["y"], case["vx"], case["vy"], G.group_corridors(t, cam), sigma)
    assert m is not None and m[0] == case["group"] and m[2] > 0.5


def test_random_track_matches_no_group():
    cam = G.Camera(56.0, (505.5, 530.2))
    t = datetime(2026, 12, 9, tzinfo=UTC)
    m = G.match_corridors(309, 452, 7.3, 5.4, G.group_corridors(t, cam), 0.9 * 17.5)   # the real non-group comet of that day
    assert m is None or m[2] < 0.25


def test_far_hemisphere_is_not_projected():
    sun = G.SunState(256.5, 0.0, 0.98, 0.042)
    xi, eta = G.ecliptic_to_offsets(76.5, 5.0, sun)          # opposite the Sun
    assert np.isnan(xi) and np.isnan(eta)
    xi, _ = G.ecliptic_to_offsets(250.0, 0.0, sun)
    assert np.isfinite(xi)
