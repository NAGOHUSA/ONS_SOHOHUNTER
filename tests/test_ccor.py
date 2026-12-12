"""NOAA CCOR-1 / CCOR-2 support: header geometry, lens model, report pixel
frames, the FITS reduction and the camera-specific clean-up steps. No network:
the header values are copied from real frames of 2026-12-12 / 2026-12-11."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from hunter import geometry as G
from hunter.catalog.base import KnownObject, match_known
from hunter.catalog.sungrazer import Report, to_pipeline_xy
from hunter.config import INSTRUMENTS, for_instrument, load_config
from hunter.imaging import pad_square
from hunter.pipeline import flag_detector_columns, flatten_for_display, sun_from_header
from hunter.sources.ccor_swpc import CcorSwpc, ecliptic_pole_angle, geometry_from_header, reduce_fits

UTC = timezone.utc

# CCOR1_1B_20261212T120025 (GOES-19), full-resolution 2048x1920 header
HDR_CCOR1 = {
    "NAXIS1": 2048, "NAXIS2": 1920, "DATE-OBS": "2026-12-12T12:00:25.671", "LEVEL": "1B",
    "CRPIX1": 1046.9281046400001, "CRPIX2": 952.94145667, "CRVAL1": 0.20717389015889504, "CRVAL2": -0.13970050750945995,
    "CDELT1": 0.005370007103014486, "CDELT2": 0.005370007103014486, "CTYPE1": "HPLN-ZPN",
    "PC1_1": 0.9827329354068571, "PC1_2": 0.18502966699051784, "PC2_1": -0.18502966699051784, "PC2_2": 0.9827329354068571,
    "CDELT1A": -0.00537000710301448, "CDELT2A": 0.005370007103014486, "CRVAL1A": 259.00221831750054, "CRVAL2A": -23.16222199669751,
    "PC1_1A": 0.9998942011114278, "PC1_2A": -0.014546016077934, "PC2_1A": 0.014546016077934, "PC2_2A": 0.9998942011114278,
    "PV2_0": -8e-07, "PV2_1": 1.0012, "PV2_2": -0.0056, "PV2_3": 1.0, "RSUN_ARC": 974.2726067846669,
    "HAEX_OBS": 25295512653.289642, "HAEY_OBS": 145098233296.91653, "HAEZ_OBS": -7196846.192571331,      # metres
    "SM_ANGLE": 0.7489373087882996, "M_RADIUS": 0.004104092717170715, "E_ECLPSE": 0, "M_ECLPSE": 0,
}


def test_header_geometry_matches_the_real_frame():
    g = geometry_from_header(HDR_CCOR1)
    # Sun centre measured independently: the stars theta Oph, xi Oph, 44 Oph, 51 Oph land within 2 px with it
    assert g["sun_center"] == pytest.approx([501.3, 474.1], abs=0.3)
    assert g["plate_scale"] == pytest.approx(38.664, abs=0.01)          # twice the 2048-px scale
    assert g["roll_deg"] == pytest.approx(3.5, abs=0.2)                 # celestial north up, 9 days before the solstice
    assert g["parity_ok"] and g["radial"] == [-8e-07, 1.0012, -0.0056, 1.0]
    assert np.linalg.norm(g["observer_hae_au"]) == pytest.approx(0.9845, abs=0.001)      # metres recognised
    assert g["sun_moon_deg"] == pytest.approx(42.9, abs=0.1) and not g["earth_eclipse"]


def test_observer_position_in_km_is_recognised():
    h = dict(HDR_CCOR1, HAEX_OBS=28113825.2593, HAEY_OBS=143202085.773, HAEZ_OBS=-169820.28422)     # CCOR-2 writes km
    assert np.linalg.norm(geometry_from_header(h)["observer_hae_au"]) == pytest.approx(0.9755, abs=0.001)


def test_header_without_wcs_gives_no_geometry():
    assert geometry_from_header({"NAXIS2": 1920}) is None


def test_ecliptic_pole_angle_through_the_year():
    assert abs(ecliptic_pole_angle(270.0, -23.44)) < 0.05               # December solstice: both norths agree
    assert abs(ecliptic_pole_angle(0.0, 0.0)) == pytest.approx(23.44, abs=0.01)          # March equinox
    assert ecliptic_pole_angle(0.0, 0.0) == pytest.approx(-ecliptic_pole_angle(180.0, 0.0), abs=1e-6)


def test_sun_from_header_uses_both_ends_of_the_window():
    lon0 = np.radians(80.0)
    p0 = [0.985 * np.cos(lon0), 0.985 * np.sin(lon0), 0.0]
    lon1 = np.radians(80.0 + 0.0424 * 8)                                # the Sun moves ~0.0424 deg/h in December
    p1 = [0.985 * np.cos(lon1), 0.985 * np.sin(lon1), 0.0]
    sun = sun_from_header({"observer": [("2026-12-12T04:00:00", p0), ("2026-12-12T12:00:00", p1)]})
    assert sun.lon_deg == pytest.approx(260.17, abs=0.01) and sun.rate_deg_h == pytest.approx(0.0424, abs=1e-4)
    assert sun.frame == "j2000" and sun.dist_au == pytest.approx(0.985, abs=1e-3)
    assert sun_from_header(None) is None and sun_from_header({"observer": None}) is None


def test_camera_lens_polynomial_round_trip_and_size():
    plain = G.Camera(38.6641, (501.1, 506.3), 3.5, 1024)
    lens = G.Camera(38.6641, (501.1, 506.3), 3.5, 1024, (-8e-07, 1.0012, -0.0056, 1.0))
    xi, eta = np.array([0.0, 0.01, 0.09, -0.05]), np.array([0.0, -0.02, 0.03, 0.08])
    x, y = lens.offsets_to_pixel(xi, eta)
    a, b = lens.pixel_to_offsets(x, y)
    assert np.allclose(a, xi, atol=1e-9) and np.allclose(b, eta, atol=1e-9)
    # the lens differs from a tangent plane by a few px at the field edge and not at all at the Sun
    x0, y0 = plain.offsets_to_pixel(xi, eta)
    shift = np.hypot(x - x0, y - y0)
    assert shift[0] < 1e-6 and 2.0 < shift[2] < 6.0


def test_report_pixel_frames():
    c1, c3 = INSTRUMENTS["CCOR1"], INSTRUMENTS["C3"]
    assert c3.to_report_xy(309.0, 452.0) == (309.0, 452.0) and c3.report_frame["size"] == "1024x1024"
    assert c1.to_report_xy(160.5, 377.5) == (321.0, 691.0)              # half scale, 32 padded rows
    assert c1.from_report_xy(321.0, 691.0) == (160.5, 377.5)
    assert c1.report_frame == {"camera": "CCOR1", "size": "2048x1920 (CCOR1)", "scale": 2.0, "dx": 0.0, "dy": -32.0,
                               "min_positions": 3, "width": 2048, "height": 1920}
    assert INSTRUMENTS["C2"].report_min == 2 and INSTRUMENTS["C2"].known_tol == 2.5


def test_sungrazer_positions_convert_per_camera():
    rep = Report("r", "/report/x", None, "CCOR1", None, None, [], 2048, "Upper Left")
    assert to_pipeline_xy(rep, 321.0, 691.0, "CCOR1") == (160.5, 377.5)
    low = Report("r", "/report/x", None, "CCOR2", None, None, [], 2048, "Lower Left")
    assert to_pipeline_xy(low, 100.0, 1919.0, "CCOR2") == (50.0, 32.0)                # bottom-left origin, 1920 rows
    lasco = Report("r", "", None, "C3", None, None, [], 512, "Lower Left")
    assert to_pipeline_xy(lasco, 100, 100, "C3") == (200.0, 822.0)                     # unchanged LASCO behaviour


def test_pad_square():
    img = np.arange(1024 * 960, dtype=np.float32).reshape(960, 1024)
    out = pad_square(img, 1024, 32)
    assert out.shape == (1024, 1024) and out[:32].sum() == 0 and out[992:].sum() == 0 and out[32, 5] == img[0, 5]
    sq = np.ones((1024, 1024), np.float32)
    assert pad_square(sq, 1024, 32) is sq
    with pytest.raises(ValueError):
        pad_square(np.ones((960, 800), np.float32), 1024, 32)


def test_per_camera_defaults_apply_without_a_config_file(tmp_path):
    cfg = load_config(tmp_path / "missing.toml") if (tmp_path / "missing.toml").exists() else load_config(None)
    assert for_instrument(cfg, "CCOR1").track.min_points == 6 and for_instrument(cfg, "CCOR2").detect.k_detect == 5.0
    p = tmp_path / "h.toml"
    p.write_text("[CCOR1.track]\nmin_points = 7\n")
    c = for_instrument(load_config(p), "CCOR1")
    assert c.track.min_points == 7 and c.detect.edge_erode == 12                       # TOML wins, built-ins stay
    assert for_instrument(c, "CCOR1") is c                                             # idempotent


def test_reduce_fits_bins_flips_and_keeps_masked_pixels_at_zero(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    full = np.full((1920, 2048), 2.0e-12, dtype=np.float32)
    full[0:2, 0:2] = [[1e-12, 3e-12], [5e-12, 7e-12]]           # FITS bottom-left block: mean 4e-12
    full[2:4, 0:2] = [[np.nan, 1e-12], [1e-12, 1e-12]]          # one bad pixel: the binned pixel is not sky
    full[4:6, 0:2] = 0.0                                        # behind the occulter
    hdu = fits.ImageHDU(full)
    for k, v in HDR_CCOR1.items():
        if k not in ("NAXIS1", "NAXIS2"):
            hdu.header[k] = v
    src = tmp_path / "CCOR1_1B_20261212T120025_V00_NC.fits"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(src)
    dest = tmp_path / "CCOR1" / "20261212_1200_ccor1_1024.npz"
    geom = reduce_fits(src, dest)
    img = np.load(dest)["img"]
    assert img.shape == (960, 1024) and img.dtype == np.float32
    assert img[959, 0] == pytest.approx(40.0) and img[958, 0] == 0.0 and img[957, 0] == 0.0 and img[0, 0] == pytest.approx(20.0)
    assert geom["sun_center"] == pytest.approx([501.3, 474.1], abs=0.3)
    assert dest.with_suffix(".json").exists()


class _Http:
    def get_text(self, url, **kw):
        assert url.endswith("/ccor2/fits/")
        return ('<a href="CCOR2_1A_20261211T100014_V00_NC.fits">x</a> <a href="CCOR2_1A_20261211T101514_V00_NC.fits">x</a>'
                '<a href="CCOR2_1A_20261211T101514_V00_NC.fits">dup</a> <a href="CCOR2_1A_20261210T101514_V00_NC.fits">old</a>'
                '<a href="CCOR1_1B_20261211T100025_V00_NC.fits">other camera</a> <a href="notes.txt">n</a>')


def test_listing_keeps_the_window_and_the_camera():
    src = CcorSwpc(_Http())
    refs = src.list_frames("CCOR2", datetime(2026, 12, 11, 9, tzinfo=UTC), datetime(2026, 12, 11, 12, tzinfo=UTC))
    assert [r.name for r in refs] == ["20261211_1000_ccor2_1024.npz", "20261211_1015_ccor2_1024.npz"]
    assert refs[0].time == datetime(2026, 12, 11, 10, 0, 14, tzinfo=UTC) and refs[0].url.endswith("CCOR2_1A_20261211T100014_V00_NC.fits")
    assert "CCOR1" in src.instruments and "C3" not in src.instruments


def test_sources_are_only_asked_for_their_own_cameras(tmp_path):
    from hunter.cli import _gather

    class Lasco:
        name, instruments = "lasco", ("C2", "C3")

        def list_frames(self, *a):
            raise AssertionError("the LASCO archive must not be asked for CCOR frames")

    refs, paths, name, errors = _gather([Lasco()], "CCOR1", datetime(2026, 12, 11, tzinfo=UTC), datetime(2026, 12, 12, tzinfo=UTC), tmp_path)
    assert refs == [] and "no source configured for CCOR1" in errors[0]


def _cand(x, y0, cls="candidate", score=80.0):
    return {"class": cls, "score": score, "tier": "strong", "flags": [],
            "positions": [{"x": x + 0.4 * (i % 2), "y": y0 + 6.0 * i} for i in range(6)]}


def test_detector_column_tracks_are_marked_down_together():
    cfg = load_config(None)
    cands = [_cand(430.0, 700), _cand(429.2, 760), _cand(430.6, 800), _cand(120.0, 300), _cand(430.3, 740, cls="reported")]
    assert flag_detector_columns(cands, cfg) == 3
    assert all("detector_column" in c["flags"] and c["tier"] == "weak" and c["score"] == 44.0 for c in cands[:3])
    assert cands[3]["flags"] == [] and cands[3]["score"] == 80.0          # a lone vertical track (a Kreutz comet) is untouched
    assert cands[4]["flags"] == [] and cands[4]["score"] == 80.0          # an already-reported comet is never marked down
    pair = [_cand(430.0, 700), _cand(429.2, 760)]
    assert flag_detector_columns(pair, cfg) == 0


def test_reports_are_followed_a_few_hours_past_their_last_position():
    t0 = datetime(2026, 12, 8, 23, 0, tzinfo=UTC)
    rep = KnownObject("Potential Comet", "report", "sungrazer_reports", [t0, t0 + timedelta(hours=1.75)], [160.5, 173.5], [377.5, 388.0])
    vx, vy = 13.0 / 1.75, 10.5 / 1.75
    times = [t0 + timedelta(hours=3.5 + 0.25 * i) for i in range(6)]
    xs = [160.5 + vx * (3.5 + 0.25 * i) + 0.7 for i in range(6)]
    ys = [377.5 + vy * (3.5 + 0.25 * i) - 0.5 for i in range(6)]
    hit = match_known(times, xs, ys, [rep], 6.0)
    assert hit and hit[0] is rep and hit[1] < 1.5
    late = [t + timedelta(hours=4) for t in times]                        # 5.75 h past the report: too far to trust a straight line
    assert match_known(late, xs, ys, [rep], 6.0) is None
    planet = KnownObject("Mercury", "planet", "horizons", rep.times, rep.x, rep.y)
    assert match_known(times, xs, ys, [planet], 6.0) is None              # other catalogues keep the 1 h limit


def test_display_stretch_flattens_the_corona_and_keeps_a_point_source():
    yy, xx = np.mgrid[0:200, 0:200].astype(np.float32)
    img = 1000.0 + 50.0 * xx                                   # steep gradient, like the corona
    img[100, 100] *= 1.08                                      # an 8 % point source
    img[:20] = 0.0                                             # masked rows
    out = flatten_for_display(img)
    assert out.dtype == np.uint8 and out[:20].max() == 0
    assert abs(int(out[60, 50]) - 127) <= 3 and abs(int(out[150, 160]) - 127) <= 3
    assert out[100, 100] > 200
