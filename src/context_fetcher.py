"""
CropQuery — Context Fetcher
B1: Weather (Open-Meteo, free, no key)
B2: Location + agro-climatic zone (IP-based)
D1: Irrigation advisory
"""
import datetime
from typing import Optional, Dict, Any

try:
    import requests
    _REQUESTS_OK = True
except ImportError:
    _REQUESTS_OK = False

from .config import WEATHER_API_URL, GEOCODE_API_URL

_STATE_ZONE = {
    "Punjab":           "Trans-Gangetic Plains",
    "Haryana":          "Trans-Gangetic Plains",
    "Uttar Pradesh":    "Upper Gangetic Plains",
    "Bihar":            "Middle Gangetic Plains",
    "West Bengal":      "Lower Gangetic Plains",
    "Maharashtra":      "Western Plateau and Hills",
    "Karnataka":        "Southern Plateau and Hills",
    "Tamil Nadu":       "East Coast Plains and Hills",
    "Andhra Pradesh":   "East Coast Plains and Hills",
    "Telangana":        "Southern Plateau and Hills",
    "Rajasthan":        "Western Dry Region",
    "Gujarat":          "Gujarat Plains and Hills",
    "Madhya Pradesh":   "Central Plateau and Hills",
    "Odisha":           "East Coast Plains and Hills",
    "Kerala":           "Western Ghats and Coastal Plains",
    "Assam":            "North-Eastern Hills",
    "Himachal Pradesh": "Western Himalayas",
    "Uttarakhand":      "Western Himalayas",
    "Jharkhand":        "Eastern Plateau and Hills",
    "Chhattisgarh":     "Eastern Plateau and Hills",
}

def _current_season() -> str:
    m = datetime.datetime.now().month
    if 6 <= m <= 10: return "Kharif"
    elif m >= 11 or m <= 3: return "Rabi"
    return "Zaid"

_CROP_WATER_REQ: Dict[str, Dict[str, float]] = {
    "Tomato":  {"seedling":15,"vegetative":25,"flowering":40,"fruiting":45,"default":35},
    "Potato":  {"seedling":20,"vegetative":35,"flowering":40,"fruiting":40,"default":35},
    "Wheat":   {"seedling":18,"vegetative":28,"flowering":35,"fruiting":30,"default":28},
    "Rice":    {"seedling":40,"vegetative":55,"flowering":60,"fruiting":50,"default":50},
    "Corn":    {"seedling":20,"vegetative":30,"flowering":45,"fruiting":40,"default":35},
    "Grape":   {"seedling":25,"vegetative":35,"flowering":30,"fruiting":40,"default":33},
    "Apple":   {"seedling":20,"vegetative":30,"flowering":35,"fruiting":40,"default":30},
    "Cashew":  {"seedling":15,"vegetative":20,"flowering":25,"fruiting":30,"default":22},
    "Pea":     {"seedling":15,"vegetative":22,"flowering":30,"fruiting":28,"default":24},
    "Pumpkin": {"seedling":18,"vegetative":28,"flowering":35,"fruiting":40,"default":30},
    "default": {"default":30},
}

_SATURATION_THRESHOLD_MM = 100
_CARRYOVER_FACTOR        = 0.30


def spray_timing_advisory(weather_ctx: dict) -> str:
    if not weather_ctx:
        return "Check local weather before spraying."
    wind      = weather_ctx.get("wind_kmh", 0) or 0
    rain_prob = weather_ctx.get("rain_prob_6h", 0) or 0
    warnings  = []
    if wind > 15:
        warnings.append(
            f"⚠️ Wind is {wind:.0f} km/h — do not spray now. Wait for calm weather (<15 km/h)."
        )
    if rain_prob > 40:
        warnings.append(
            f"⚠️ Rain expected in next 6 hours ({rain_prob:.0f}% chance) — "
            f"spraying now will wash off the medicine. Wait."
        )
    if warnings:
        return "\n".join(warnings)
    return (
        f"✅ Good spraying conditions — wind {wind:.0f} km/h, "
        f"rain probability {rain_prob:.0f}% in next 6 hours. Safe to spray."
    )


class ContextFetcher:
    def __init__(self):
        self._location_cache: Dict[tuple, dict] = {}

    def _reverse_geocode(self, lat: float, lon: float) -> Optional[dict]:
        if not _REQUESTS_OK:
            return None
        try:
            resp = requests.get(
                GEOCODE_API_URL,
                params={"lat": lat, "lon": lon, "format": "json"},
                headers={"User-Agent": "CropQuery/1.0"},
                timeout=5,
            ).json()
            addr  = resp.get("address", {})
            state = addr.get("state", "")
            dist  = addr.get("state_district") or addr.get("county") or addr.get("city", "")
            return {
                "state":              state,
                "district":           dist,
                "latitude":           lat,
                "longitude":          lon,
                "agro_climatic_zone": _STATE_ZONE.get(state),
                "current_season":     _current_season(),
            }
        except Exception as e:
            print(f"[ContextFetcher] Reverse geocode failed: {e}")
            return None

    def get_location(
        self, lat: Optional[float] = None, lon: Optional[float] = None
    ) -> dict:
        """Resolve farm location only when explicit client lat/lon are given (no server IP fallback)."""
        if lat is None or lon is None:
            return {}
        key = (round(float(lat), 3), round(float(lon), 3))
        if key not in self._location_cache:
            self._location_cache[key] = self._reverse_geocode(float(lat), float(lon)) or {}
        return self._location_cache[key]

    def get_weather(
        self, lat: Optional[float] = None, lon: Optional[float] = None
    ) -> dict:
        """Fetch weather only when explicit client lat/lon are supplied."""
        if not _REQUESTS_OK or lat is None or lon is None:
            return {}
        try:
            params = {
                "latitude":      lat, "longitude":    lon,
                "current":       "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
                "hourly":        "precipitation_probability",
                "daily":         "precipitation_sum,temperature_2m_max",
                "past_days":     14, "forecast_days": 7, "timezone": "auto",
            }
            data    = requests.get(WEATHER_API_URL, params=params, timeout=8).json()
            current = data.get("current", {})
            daily   = data.get("daily", {})
            hourly  = data.get("hourly", {})
            precip_list  = daily.get("precipitation_sum", [])
            rainfall_14d = sum(p for p in precip_list[:14] if p) if precip_list else None
            rain_probs   = hourly.get("precipitation_probability", [])
            dates, rains, temps = (
                daily.get("time", []), daily.get("precipitation_sum", []),
                daily.get("temperature_2m_max", [])
            )
            forecast_7d = [
                {"date": d, "rain_mm": r or 0, "temp_max_c": t}
                for d, r, t in zip(dates[-7:], rains[-7:], temps[-7:])
            ]
            return {
                "temp_c":          current.get("temperature_2m"),
                "humidity_pct":    current.get("relative_humidity_2m"),
                "wind_kmh":        current.get("wind_speed_10m"),
                "rainfall_14d_mm": round(rainfall_14d, 1) if rainfall_14d is not None else None,
                "rain_prob_6h":    max(rain_probs[:6]) if rain_probs else 0,
                "forecast_7d":     forecast_7d,
            }
        except Exception as e:
            print(f"[ContextFetcher] Weather fetch failed: {e}")
            return {}

    def get_irrigation_advice(
        self,
        crop: Optional[str] = None,
        growth_stage: str = "default",
        weather_ctx: Optional[dict] = None,
    ) -> str:
        w            = weather_ctx or {}
        forecast_7d  = w.get("forecast_7d", [])
        rainfall_14d = w.get("rainfall_14d_mm") or 0
        crop_key     = crop if crop in _CROP_WATER_REQ else "default"
        stage_key    = growth_stage if growth_stage in _CROP_WATER_REQ.get(crop_key, {}) else "default"
        water_need   = _CROP_WATER_REQ[crop_key].get(stage_key, 30)
    
        # Store structured values for FastAPI to pull via getattr
        self.last_water_mm = water_need
    
        if not forecast_7d:
            self.last_irrigation_days = 3  # fallback
            return (
                f"[Irrigation] {crop or 'Crop'} needs ~{water_need} mm/week. "
                "Weather forecast unavailable — irrigate based on soil moisture."
            )
    
        rain_next_7d     = sum(d.get("rain_mm", 0) for d in forecast_7d[:7])
        recent_carryover = min(rainfall_14d * _CARRYOVER_FACTOR, water_need)
        effective_supply = rain_next_7d + recent_carryover
        deficit_mm       = max(0, water_need - effective_supply)
    
        # Estimate days until next irrigation from deficit
        daily_need = water_need / 7
        if deficit_mm <= 0:
            self.last_irrigation_days = 7
        else:
            self.last_irrigation_days = max(1, round(deficit_mm / daily_need))
    
        saturation_note = ""
        if rainfall_14d > _SATURATION_THRESHOLD_MM:
            saturation_note = (
                f" ⚠️ Heavy rain in last 14 days ({rainfall_14d:.0f} mm) — "
                "soil may be saturated. Check before irrigating."
            )
        best_day = sorted(forecast_7d[:4], key=lambda d: d.get("rain_mm", 0))[0]["date"]
        crop_label = crop or "Your crop"
        if deficit_mm <= 0:
            return (
                f"[Irrigation] {crop_label} needs {water_need} mm/week. "
                f"Forecast rain ({rain_next_7d:.0f} mm) + carry-over ({recent_carryover:.0f} mm) "
                f"covers this week — no additional irrigation needed." + saturation_note
            )
        return (
            f"[Irrigation] {crop_label} needs {water_need} mm/week. "
            f"Forecast: {rain_next_7d:.0f} mm + ~{recent_carryover:.0f} mm carry-over "
            f"= {effective_supply:.0f} mm — irrigate {deficit_mm:.0f} mm deficit. "
            f"Best window: {best_day} (lowest rain). "
            f"Avoid irrigating on days with >40% rain probability." + saturation_note
        )