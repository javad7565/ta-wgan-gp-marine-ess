"""Site registry: eight marine points stratified by wind regime (Table 1 of the paper).

All points were checked to be open sea (Section S2 of the supplement). ``check_site`` records what the data
provider returned for the point (snapped grid coordinates, DEM elevation) so
the manifest carries the evidence for that check.
"""
from dataclasses import asdict, dataclass

ERA5_GRID_DEG = 0.25


@dataclass(frozen=True)
class Site:
    sid: str
    region: str
    regime: str
    lat: float
    lon: float

    def to_dict(self):
        return asdict(self)


SITES = {s.sid: s for s in (
    Site("S1", "Gulf of Oman", "semi-enclosed, low wind", 25.00, 58.00),
    Site("S2", "Persian Gulf", "enclosed, Shamal events", 26.50, 52.00),
    Site("S3", "Arabian Sea", "monsoon", 18.00, 62.00),
    Site("S4", "Red Sea", "channelled, persistent", 20.00, 38.50),
    Site("S5", "North Sea (near FINO1)", "mid-latitude storm track", 54.00, 6.50),
    Site("S6", "Baltic (near Kriegers Flak, DK2)", "semi-enclosed, mid-latitude", 55.00, 13.00),
    Site("S7", "Central Mediterranean", "mixed, seasonal", 35.50, 18.00),
    Site("S8", "Tropical Atlantic", "trade winds, steady", 15.00, -40.00),
)}

# names of S1 and S2 in an earlier data layout
LEGACY_ROUTE = {"S1": "gulf_of_oman", "S2": "persian_gulf"}


def on_grid(lat, lon, res=ERA5_GRID_DEG, tol=1e-6):
    """True if (lat, lon) sits on a regular ``res``-degree grid node."""
    return all(abs(v / res - round(v / res)) < tol for v in (lat, lon))


def check_site(site, provider_meta, max_snap_deg=ERA5_GRID_DEG / 2):
    """Compare a site with what the provider returned for it.

    ``provider_meta`` holds ``grid_lat``, ``grid_lon`` and ``elevation`` as
    reported by Open-Meteo (elevation comes from a 90 m DEM at the requested
    point and is 0 over open sea). Returns a dict of checks; ``ok`` is False
    when the point looks like land or the grid snap is larger than half a cell.
    Coastal cells can still pass with elevation 0, so this is a screen, not a
    proof; the manifest keeps the numbers for a manual check.
    """
    snap = max(abs(provider_meta["grid_lat"] - site.lat),
               abs(provider_meta["grid_lon"] - site.lon))
    elev = provider_meta.get("elevation")
    land = elev is not None and elev > 0.0
    return {
        "on_0p25_grid": on_grid(site.lat, site.lon),
        "grid_lat": provider_meta["grid_lat"],
        "grid_lon": provider_meta["grid_lon"],
        "snap_deg": round(float(snap), 5),
        "elevation_m": elev,
        "possible_land": bool(land),
        "ok": bool(not land and snap <= max_snap_deg + 1e-9),
    }
