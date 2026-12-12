"""Sky geometry for SOHO/LASCO frames.

Everything here is pure maths (no I/O) so it can be unit-tested offline:

* low-precision solar ephemeris (Meeus, ch. 25) -> observer position
* tangent-plane projection of ecliptic directions / heliocentric positions
  into LASCO pixel coordinates (origin upper-left, x right, y down)
* expected sidereal drift of background stars
* escape-speed gate (upper bound on apparent speed of a near-Sun body)
* near-parabolic orbit propagation (Barker's equation) and the projected
  "corridors" followed by the Kreutz / Meyer / Marsden / Kracht groups

Conventions
-----------
The public LASCO JPEGs from soho.nascom.nasa.gov are 1024x1024, with the
image "up" axis aligned to ecliptic north (verified from star drift on real
frames: stars move along +x with no y component). ``roll_deg`` rotates the
projected sky counter-clockwise in the image if a source is oriented
differently; the pipeline measures it from the star drift on every run.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

ARCSEC_PER_RAD = 206264.806247
AU_KM = 149_597_870.7
RSUN_KM = 695_700.0
RSUN_AU = RSUN_KM / AU_KM
GAUSS_K = 0.01720209895          # rad/day, Gaussian gravitational constant
V_ESC_SURFACE_KMS = 617.6        # solar escape speed at 1 Rsun
L1_FRACTION = 0.99               # SOHO sits ~1% of the way from Earth to Sun
PRECESSION_DEG_PER_CENTURY = 1.396971


# --------------------------------------------------------------------------
# time
# --------------------------------------------------------------------------
def julian_day(dt: datetime) -> float:
    """Julian Day (UTC ~ TT at the accuracy needed here)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    return dt.timestamp() / 86400.0 + 2440587.5


def centuries_j2000(dt: datetime) -> float:
    return (julian_day(dt) - 2451545.0) / 36525.0


# --------------------------------------------------------------------------
# Sun / observer
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SunState:
    """Apparent Sun as seen by the observer.

    lon_deg / lat_deg : ecliptic-of-date direction of the Sun (degrees)
    dist_au           : observer-Sun distance
    rate_deg_h        : d(lon)/dt in degrees per hour
    source            : "meeus-geocentric" or "horizons-soho"
    frame             : Horizons reports spacecraft-centred longitudes in the
                        J2000 ecliptic (checked against star positions on real
                        C3 frames), Meeus gives ecliptic of date.
    """
    lon_deg: float
    lat_deg: float
    dist_au: float
    rate_deg_h: float
    source: str = "meeus-geocentric"
    frame: str = "date"   # "date" = ecliptic of date, "j2000" = J2000 ecliptic

    @property
    def rsun_arcsec(self) -> float:
        return math.degrees(math.asin(RSUN_AU / self.dist_au)) * 3600.0


def _sun_true(dt: datetime) -> tuple[float, float]:
    """True geometric geocentric longitude (deg, of date) and distance (AU)."""
    T = centuries_j2000(dt)
    L0 = 280.46646 + 36000.76983 * T + 0.0003032 * T * T
    M = math.radians(357.52911 + 35999.05029 * T - 0.0001537 * T * T)
    e = 0.016708634 - 0.000042037 * T - 0.0000001267 * T * T
    C = ((1.914602 - 0.004817 * T - 0.000014 * T * T) * math.sin(M)
         + (0.019993 - 0.000101 * T) * math.sin(2 * M)
         + 0.000289 * math.sin(3 * M))
    lon = (L0 + C) % 360.0
    nu = M + math.radians(C)
    R = 1.000001018 * (1 - e * e) / (1 + e * math.cos(nu))
    return lon, R


def sun_state_meeus(dt: datetime, observer_fraction: float = L1_FRACTION) -> SunState:
    """Geocentric apparent Sun scaled to L1. Good to ~0.01 deg for Earth, but
    SOHO's halo orbit moves the apparent Sun by up to ~0.26 deg, so use the
    Horizons provider when sub-degree positions of *other* bodies matter.
    ``observer_fraction`` = 1 for an Earth-orbiting observer (GOES)."""
    lon, R = _sun_true(dt)
    T = centuries_j2000(dt)
    omega = math.radians(125.04 - 1934.136 * T)
    app = (lon - 0.00569 - 0.00478 * math.sin(omega)) % 360.0
    from datetime import timedelta
    lon2, _ = _sun_true(dt + timedelta(hours=1))
    rate = ((lon2 - lon + 540.0) % 360.0) - 180.0
    return SunState(app, 0.0, R * observer_fraction, rate, "meeus-geocentric")


def sun_state_from_observer(obs_au: Sequence[float], rate_deg_h: float, source: str = "frame-header",
                            frame: str = "j2000") -> SunState:
    """Sun as seen from a heliocentric ecliptic observer position (AU): the
    spacecraft position NOAA writes into every CCOR header (HAE axes)."""
    x, y, z = (float(v) for v in obs_au)
    r = math.sqrt(x * x + y * y + z * z)
    return SunState(math.degrees(math.atan2(-y, -x)) % 360.0, math.degrees(math.asin(-z / r)), r, rate_deg_h, source, frame)


def observer_helio_j2000(dt: datetime, observer_fraction: float = L1_FRACTION) -> np.ndarray:
    """Approximate heliocentric J2000-ecliptic position of the observer (AU):
    on the Sun-Earth line, at ``observer_fraction`` of Earth's distance."""
    lon, R = _sun_true(dt)
    T = centuries_j2000(dt)
    lon_e = math.radians((lon + 180.0 - PRECESSION_DEG_PER_CENTURY * T) % 360.0)
    r = R * observer_fraction
    return np.array([r * math.cos(lon_e), r * math.sin(lon_e), 0.0])


# --------------------------------------------------------------------------
# camera model
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Camera:
    """Pixel geometry of one instrument/product."""
    plate_scale: float                 # arcsec / pixel
    center: tuple[float, float]        # Sun centre (x, y), origin upper-left
    roll_deg: float = 0.0              # CCW rotation of sky in the image
    size: int = 1024
    # Lens mapping, if it is not a plain tangent plane: radius on the detector (radians at the
    # nominal plate scale) = sum(radial[m] * theta**m), theta = angle from the axis. This is the
    # FITS "ZPN" polynomial the CCOR headers carry; it differs from tan(theta) by ~0.6 % (3 px)
    # at the edge of the CCOR-1 field. Applied about the Sun, which is within 25 px of the true
    # optical axis: that shortcut costs < 0.5 px at the very edge.
    radial: tuple[float, ...] | None = None

    def _lens(self, theta):
        return sum(c * theta ** m for m, c in enumerate(self.radial))

    def _distort(self, xi, eta):
        """Tangent-plane offsets -> offsets as this lens images them."""
        t = np.hypot(xi, eta)                                   # tan(theta)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(t > 1e-9, self._lens(np.arctan(t)) / t, 1.0)
        return xi * f, eta * f

    def _undistort(self, xi, eta):
        R = np.hypot(xi, eta)
        theta = R.copy() if isinstance(R, np.ndarray) else np.asarray(R, dtype=float)
        c = self.radial
        for _ in range(4):                                      # Newton: converges in 2-3 steps at these angles
            d = sum(m * c[m] * theta ** (m - 1) for m in range(1, len(c)))
            theta = theta - (self._lens(theta) - R) / np.where(np.abs(d) > 1e-9, d, 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(R > 1e-9, np.tan(theta) / R, 1.0)
        return xi * f, eta * f

    def offsets_to_pixel(self, xi_rad, eta_rad):
        """Tangent-plane offsets (east, north; radians) -> pixel (x, y)."""
        xi, eta = np.asarray(xi_rad, dtype=float), np.asarray(eta_rad, dtype=float)
        if self.radial is not None:
            xi, eta = self._distort(xi, eta)
        xi = xi * ARCSEC_PER_RAD / self.plate_scale
        eta = eta * ARCSEC_PER_RAD / self.plate_scale
        c, s = math.cos(math.radians(self.roll_deg)), math.sin(math.radians(self.roll_deg))
        # unrolled: east is -x, north is -y (y grows downward)
        dx, dy = -xi, -eta
        return self.center[0] + c * dx + s * dy, self.center[1] - s * dx + c * dy

    def pixel_to_offsets(self, x, y):
        """Inverse of :meth:`offsets_to_pixel` (returns radians east, north)."""
        px = np.asarray(x, dtype=float) - self.center[0]
        py = np.asarray(y, dtype=float) - self.center[1]
        c, s = math.cos(math.radians(self.roll_deg)), math.sin(math.radians(self.roll_deg))
        dx, dy = c * px - s * py, s * px + c * py
        k = self.plate_scale / ARCSEC_PER_RAD
        if self.radial is not None:
            return self._undistort(-dx * k, -dy * k)
        return -dx * k, -dy * k

    def radius_rsun(self, x, y, rsun_arcsec: float):
        """Projected distance from Sun centre in solar radii."""
        r_px = np.hypot(np.asarray(x, float) - self.center[0], np.asarray(y, float) - self.center[1])
        return r_px * self.plate_scale / rsun_arcsec

    def position_angle_deg(self, x, y):
        """Position angle from (ecliptic) north through east, degrees 0..360."""
        xi, eta = self.pixel_to_offsets(x, y)
        return np.degrees(np.arctan2(xi, eta)) % 360.0

    def km_per_pixel(self, dist_au: float) -> float:
        return self.plate_scale / ARCSEC_PER_RAD * dist_au * AU_KM


def ecliptic_to_offsets(lon_deg, lat_deg, sun: SunState):
    """Gnomonic offsets (east, north; radians) of a direction given in
    ecliptic-of-date coordinates, about the apparent Sun."""
    lon = np.radians(np.asarray(lon_deg, float))
    lat = np.radians(np.asarray(lat_deg, float))
    l0, b0 = math.radians(sun.lon_deg), math.radians(sun.lat_deg)
    cosc = np.sin(b0) * np.sin(lat) + np.cos(b0) * np.cos(lat) * np.cos(lon - l0)
    # A gnomonic projection maps the far hemisphere back onto the image, mirrored.
    # Anything more than ~80 deg from the Sun is simply not in a coronagraph: NaN.
    cosc = np.where(cosc > 0.17, cosc, np.nan)
    xi = np.cos(lat) * np.sin(lon - l0) / cosc
    eta = (np.cos(b0) * np.sin(lat) - np.sin(b0) * np.cos(lat) * np.cos(lon - l0)) / cosc
    return xi, eta


def helio_to_offsets(body_xyz: np.ndarray, obs_xyz: np.ndarray):
    """Offsets (east, north; radians) of heliocentric position(s) seen from
    ``obs_xyz`` relative to the Sun's direction. Both in ecliptic axes."""
    body = np.atleast_2d(np.asarray(body_xyz, float))
    obs = np.asarray(obs_xyz, float)
    s = -obs / np.linalg.norm(obs)                 # unit vector observer -> Sun
    north = np.array([0.0, 0.0, 1.0])
    east = np.cross(north, s)
    east /= np.linalg.norm(east)
    nrt = np.cross(s, east)
    d = body - obs
    depth = d @ s
    return (d @ east) / depth, (d @ nrt) / depth


# --------------------------------------------------------------------------
# stars
# --------------------------------------------------------------------------
def equatorial_to_ecliptic_j2000(ra_deg: float, dec_deg: float) -> tuple[float, float]:
    eps = math.radians(23.4392911)
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    lon = math.atan2(math.sin(ra) * math.cos(eps) + math.tan(dec) * math.sin(eps), math.cos(ra))
    lat = math.asin(math.sin(dec) * math.cos(eps) - math.cos(dec) * math.sin(eps) * math.sin(ra))
    return math.degrees(lon) % 360.0, math.degrees(lat)


def star_pixel(ra_deg: float, dec_deg: float, dt: datetime, sun: SunState, cam: Camera):
    """Pixel position of a fixed star (J2000 RA/Dec) at time ``dt``."""
    lon, lat = equatorial_to_ecliptic_j2000(ra_deg, dec_deg)
    if sun.frame == "date":       # bring the star into the Sun's frame
        lon = lon + PRECESSION_DEG_PER_CENTURY * centuries_j2000(dt)
    xi, eta = ecliptic_to_offsets(lon, lat, sun)
    x, y = cam.offsets_to_pixel(xi, eta)
    return float(x), float(y)


def expected_star_drift(sun: SunState, cam: Camera) -> tuple[float, float]:
    """Expected drift of background stars in pixels/hour (vx, vy).

    The Sun moves east along the ecliptic, so stars slide west (+x when
    roll = 0) at d(lambda_sun)/dt. Stars off the ecliptic move slightly
    slower (cos beta); over a LASCO field that is <1 %."""
    speed = sun.rate_deg_h * 3600.0 / cam.plate_scale
    c, s = math.cos(math.radians(cam.roll_deg)), math.sin(math.radians(cam.roll_deg))
    return speed * c, -speed * s


# --------------------------------------------------------------------------
# physics gate
# --------------------------------------------------------------------------
def escape_speed_px_h(r_rsun, cam: Camera, sun: SunState,
                      margin: float = 1.25, observer_kms: float = 35.0):
    """Upper bound on the apparent speed (px/h) of a body bound to / falling
    past the Sun, seen at projected distance ``r_rsun``.

    True distance >= projected distance, so |v| <= v_esc(r_proj). ``margin``
    and ``observer_kms`` absorb SOHO's own motion and measurement error.
    Objects close to the spacecraft (dust, debris) can legitimately exceed
    this, which is exactly why it is useful as a flag."""
    r = np.maximum(np.asarray(r_rsun, float), 1.0)
    v_kms = V_ESC_SURFACE_KMS / np.sqrt(r) * margin + observer_kms
    return v_kms * 3600.0 / cam.km_per_pixel(sun.dist_au)


def gravity_px_h2(r_rsun, cam: Camera, sun: SunState):
    """Solar gravitational acceleration at projected distance ``r_rsun``,
    in px/h^2. The largest curvature a ballistic near-Sun body can show, so
    it bounds how far a track may bend away from a straight-line prediction."""
    r = np.maximum(np.asarray(r_rsun, float), 1.0)
    g_km_s2 = 0.274 / (r * r)                       # 274 m/s^2 at the solar surface
    return g_km_s2 * 3600.0 ** 2 / cam.km_per_pixel(sun.dist_au)


# --------------------------------------------------------------------------
# near-parabolic orbits and group corridors
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Elements:
    q: float       # perihelion distance, AU
    i: float       # inclination, deg (J2000 ecliptic)
    om: float      # longitude of ascending node, deg
    w: float       # argument of perihelion, deg
    des: str = ""


def parabolic_position(el: Elements, tau_days) -> np.ndarray:
    """Heliocentric J2000-ecliptic position (AU) ``tau_days`` after perihelion
    for a parabolic orbit (Barker's equation). Shape (..., 3)."""
    tau = np.asarray(tau_days, float)
    W = 3.0 * GAUSS_K / math.sqrt(2.0) * tau / el.q ** 1.5
    G = W / 2.0
    Y = np.cbrt(G + np.sqrt(G * G + 1.0))
    s = Y - 1.0 / Y                                # tan(true anomaly / 2)
    xp, yp = el.q * (1.0 - s * s), 2.0 * el.q * s  # perifocal frame
    w, om, inc = map(math.radians, (el.w, el.om, el.i))
    cw, sw, co, so, ci, si = math.cos(w), math.sin(w), math.cos(om), math.sin(om), math.cos(inc), math.sin(inc)
    px, py, pz = cw * co - sw * so * ci, cw * so + sw * co * ci, sw * si
    qx, qy, qz = -sw * co - cw * so * ci, -sw * so + cw * co * ci, cw * si
    return np.stack([xp * px + yp * qx, xp * py + yp * qy, xp * pz + yp * qz], axis=-1)


_GROUPS_FILE = Path(__file__).with_name("data") / "groups.json"


def load_groups(path: Path | None = None) -> dict[str, list[Elements]]:
    """Group member elements (from JPL Horizons; see data/groups.json)."""
    raw = json.loads((path or _GROUPS_FILE).read_text())
    return {g: [Elements(m["q"], m["i"], m["om"], m["w"], m.get("des", "")) for m in members]
            for g, members in raw["members"].items()}


@dataclass
class Corridor:
    group: str
    des: str
    tau_days: np.ndarray    # time from perihelion for each sample
    xy: np.ndarray          # (n, 2) pixel positions
    v: np.ndarray           # (n, 2) apparent velocity, px / hour


def _tau_grid(span_days: float, n: int = 240) -> np.ndarray:
    # denser near perihelion where motion is fastest
    u = np.linspace(-1.0, 1.0, n)
    return np.sign(u) * (np.abs(u) ** 2.2) * span_days


def group_corridors(dt: datetime, cam: Camera, groups: dict[str, list[Elements]] | None = None,
                    span_days: float = 3.0, max_r_px: float | None = None,
                    observer_fraction: float = L1_FRACTION) -> list[Corridor]:
    """Projected track of every group member orbit as it would appear at
    ``dt`` for *any* perihelion time: the locus a group comet must lie on,
    plus the apparent velocity it would have at each point."""
    groups = groups or load_groups()
    obs0 = observer_helio_j2000(dt, observer_fraction)
    from datetime import timedelta
    h = 0.5 / 24.0                                   # +-30 min for velocity
    obs_p = observer_helio_j2000(dt + timedelta(days=h), observer_fraction)
    obs_m = observer_helio_j2000(dt - timedelta(days=h), observer_fraction)
    max_r = max_r_px if max_r_px is not None else cam.size * 0.75
    taus = _tau_grid(span_days)
    out: list[Corridor] = []
    for gname, members in groups.items():
        for el in members:
            def proj(tau, obs):
                xi, eta = helio_to_offsets(parabolic_position(el, tau), obs)
                x, y = cam.offsets_to_pixel(xi, eta)
                return np.stack([x, y], axis=-1)
            p0 = proj(taus, obs0)
            vel = (proj(taus + h, obs_p) - proj(taus - h, obs_m)) / (2 * h * 24.0)
            keep = np.hypot(p0[:, 0] - cam.center[0], p0[:, 1] - cam.center[1]) <= max_r
            if keep.sum() >= 2:
                out.append(Corridor(gname, el.des, taus[keep], p0[keep], vel[keep]))
    return out


def match_corridors(x: float, y: float, vx: float, vy: float, corridors: Sequence[Corridor],
                    sigma_pos_px: float, sigma_v_frac: float = 0.30, sigma_v_floor: float = 1.5):
    """Best group match for a track at (x, y) moving (vx, vy) px/h.

    Returns ``(group, des, match 0..1, days_to_perihelion)`` or ``None``.
    ``match`` = exp(-d^2/2) with d the combined position + velocity distance
    in sigmas. It is a consistency measure, not an identification."""
    best = None
    for c in corridors:
        dpos2 = ((c.xy[:, 0] - x) ** 2 + (c.xy[:, 1] - y) ** 2) / sigma_pos_px ** 2
        speed = np.hypot(c.v[:, 0], c.v[:, 1])
        sv = np.maximum(sigma_v_frac * speed, sigma_v_floor)
        dv2 = ((c.v[:, 0] - vx) ** 2 + (c.v[:, 1] - vy) ** 2) / sv ** 2
        d2 = dpos2 + dv2
        k = int(np.argmin(d2))
        if best is None or d2[k] < best[0]:
            best = (float(d2[k]), c.group, c.des, float(-c.tau_days[k]))
    if best is None:
        return None
    return best[1], best[2], float(math.exp(-best[0] / 2.0)), best[3]
