"""Arterial-pressure features from 20-second waveform windows.

Input: (5000, 5) at 250 Hz. Output: 29 features per window.
A saved 54-feature model must be retrained before using this feature set.
"""


from functools import cached_property


import numpy as np


from scipy.ndimage import uniform_filter1d


from scipy.signal import butter, find_peaks, sosfiltfilt


FS = 250


N_SAMPLES = 20 * FS


N_CHANNELS = 5


FEATURE_VERSION = "arterial_pressure_based_approach"


_EPS = 1e-10


_FEATURES = []


_PULSE_FILTER = butter(3, 12, fs=FS, output="sos")


def _feature(group):
    """Register a feature and its group."""
    def register(function):
        function.feature_group = group
        _FEATURES.append(function)
        return function
    return register


def _ratio(a, b):
    return float(a / b) if np.isfinite(a) and np.isfinite(b) and abs(b) > _EPS else np.nan


def _median(values):
    return float(np.median(values)) if len(values) else np.nan


def _cv(values):
    return _ratio(np.std(values), abs(np.mean(values))) if len(values) else np.nan


def _relative_range(values):
    return _ratio(np.ptp(np.percentile(values, [5, 95])), abs(_median(values))) if len(values) >= 3 else np.nan


def _end_change(values):
    """Difference between the last and first third medians."""
    if len(values) < 3:
        return np.nan
    n = max(1, len(values) // 3)
    return float(np.median(values[-n:]) - np.median(values[:n]))


def _slope(times, values):
    """Median pairwise slope."""
    if len(values) < 3:
        return np.nan
    i, j = np.triu_indices(len(values), k=1)
    dt = times[j] - times[i]
    good = dt > _EPS
    return _median((values[j[good]] - values[i[good]]) / dt[good])


def _longest_run(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return int(lengths.max()) if len(lengths) else 0


class _Trace:
    """A cleaned waveform trace."""
    def __init__(self, raw, column):
        good = np.isfinite(raw)
        if column == 0:
            good &= (raw >= 20) & (raw <= 260)
        elif column == 4:
            good &= (raw >= -1) & (raw <= 100)
        else:
            good &= np.abs(raw) < 1e6
        self.valid = good
        self.invalid_fraction = float(1 - np.mean(good))
        self.longest_gap = _longest_run(~good)
        self.usable = bool(np.mean(good) >= 0.8)
        self.values = (np.interp(np.arange(len(raw)), np.flatnonzero(good), raw[good])
                       if good.any() else np.zeros(len(raw)))
        self.span = float(np.ptp(np.percentile(self.values, [1, 99])))
        self.flat = bool(self.span < 1e-6)
        self.pulsatile = self.usable and not self.flat and self.longest_gap <= FS // 2

    @cached_property
    def stats(self):
        if not self.usable:
            return np.full(4, np.nan)
        observed = self.values[self.valid]
        mean, std = float(np.mean(observed)), float(np.std(observed))
        if std < 1e-6:
            return np.array([mean, std, 0.0, 0.0])
        z = np.clip((observed - mean) / std, -10, 10)
        return np.array([mean, std, np.mean(z ** 3), np.mean(z ** 4) - 3])


def _empty_pulses():
    result = {key: np.array([], dtype=float) for key in (
        "time", "sbp", "dbp", "amplitude", "map", "duration", "rise",
        "rise_fraction", "width_fraction", "area_fraction", "dpdt", "decay")}
    result.update(feet=np.array([], dtype=int), peaks=np.array([], dtype=int),
                  sequence=np.array([], dtype=int), quality=0.0)
    return result


def _pulses(trace, arterial=False):
    """Find complete foot-to-foot beats."""
    result = _empty_pulses()
    if not trace.pulsatile:
        return result
    values = trace.values
    if not arterial:
        values = (values - np.median(values)) / max(trace.span, _EPS)
    smooth = sosfiltfilt(_PULSE_FILTER, values)
    ac = smooth - uniform_filter1d(smooth, size=2 * FS + 1, mode="nearest")
    prominence = max(0.18 * np.ptp(np.percentile(ac, [5, 95])), 3.0 if arterial else 0.04)
    peaks, _ = find_peaks(ac, distance=int(0.30 * FS), prominence=prominence)
    peaks = peaks[(peaks >= int(0.15 * FS)) & (peaks < len(smooth) - int(0.15 * FS))]
    if len(peaks) < 5:
        return result
    feet = []
    for previous, peak in zip(peaks[:-1], peaks[1:]):
        start, end = previous + int(0.10 * FS), peak - int(0.02 * FS)
        feet.append(start + int(np.argmin(smooth[start:end])))
    rows = []
    for k in range(len(feet) - 1):
        left, right, peak = feet[k], feet[k + 1], int(peaks[k + 1])
        duration, rise = (right - left) / FS, (peak - left) / FS
        amplitude = float(smooth[peak] - smooth[left])
        if not (0.30 <= duration <= 2.0 and 0.025 <= rise <= 0.70 * duration):
            continue
        if amplitude < (3.0 if arterial else 0.04):
            continue
        segment = smooth[left:right + 1]
        baseline = np.linspace(segment[0], segment[-1], len(segment))
        normalized = np.clip((segment - baseline) / amplitude, -0.25, 1.5)
        rows.append(dict(
            time=peak / FS, sbp=smooth[peak], dbp=smooth[left], amplitude=amplitude,
            map=float(np.mean(segment)), duration=duration, rise=rise,
            rise_fraction=rise / duration, width_fraction=float(np.mean(normalized >= 0.5)),
            area_fraction=float(np.mean(normalized)),
            dpdt=float(np.max(np.diff(smooth[left:peak + 1])) * FS),
            decay=float((smooth[right] - smooth[peak]) / ((right - peak) / FS)),
            feet=left, peaks=peak, sequence=k))
    if len(rows) < 3:
        return result
    for key in result:
        if key != "quality":
            dtype = int if key in ("feet", "peaks", "sequence") else float
            result[key] = np.array([row[key] for row in rows], dtype=dtype)
    result["quality"] = float(len(rows) / max(1, len(peaks) - 2) * min(1, len(rows) / 8))
    return result


def _pulse_summary(pulses):
    out = {key: _median(pulses[key]) for key in (
        "sbp", "dbp", "amplitude", "map", "rise", "rise_fraction",
        "width_fraction", "area_fraction", "dpdt", "decay")}
    out["hr"] = _ratio(60, _median(pulses["duration"]))
    out["interval_cv"] = _cv(pulses["duration"])
    differences = np.diff(pulses["duration"])[np.diff(pulses["sequence"]) == 1]
    out["interval_rmssd"] = float(np.sqrt(np.mean(differences ** 2))) if len(differences) else np.nan
    out["amplitude_cv"] = _cv(pulses["amplitude"])
    out["amplitude_relative_range"] = _relative_range(pulses["amplitude"])
    for key in ("sbp", "dbp", "amplitude"):
        out[key + "_change"] = _end_change(pulses[key])
    out["amplitude_relative_change"] = _ratio(out["amplitude_change"], out["amplitude"])
    out["pulse_pressure_ratio"] = _ratio(out["amplitude"], out["sbp"])
    out["quality"] = pulses["quality"]
    return out


class _Window(np.ndarray):
    """Waveform array with feature caches for one window."""

    def __new__(cls, x):
        raw = np.asarray(x, dtype=np.float64)
        if raw.shape != (N_SAMPLES, N_CHANNELS):
            raise ValueError(f"Expected a (5000, 5) window at 250 Hz; received {raw.shape}.")
        obj = raw.view(cls)
        obj._traces = {}
        return obj

    def trace(self, column):
        if column not in self._traces:
            self._traces[column] = _Trace(np.asarray(self)[:, column], column)
        return self._traces[column]

    @cached_property
    def pressure(self):
        keys = (
            "mean", "last5", "last2", "min2", "max2", "p10", "p90", "skew",
            "slope20", "slope5", "change5", "rebound", "slope_change",
            "residual_mad", "up_fraction", "fraction65", "fraction70",
            "deficit65", "last5_fraction70", "longest70", "terminal65",
        )
        out = dict.fromkeys(keys, np.nan)
        trace = self.trace(0)
        if not trace.usable:
            return out
        values, valid = trace.values, trace.valid
        out.update(mean=trace.stats[0], skew=trace.stats[2],
                   p10=float(np.percentile(values[valid], 10)),
                   p90=float(np.percentile(values[valid], 90)))

        def observed_mean(start, end):
            mask = valid[start:end]
            return float(np.mean(values[start:end][mask])) if np.mean(mask) >= 0.8 else np.nan

        first5 = observed_mean(0, 5 * FS)
        out["last5"] = observed_mean(15 * FS, N_SAMPLES)
        out["change5"] = out["last5"] - first5

        # Two-second moving means at 0.5-second intervals.
        width, step = 2 * FS, FS // 2
        starts = np.arange(0, N_SAMPLES - width + 1, step)
        ends = starts + width
        sums = np.r_[0.0, np.cumsum(np.where(valid, values, 0.0))]
        counts = np.r_[0, np.cumsum(valid)]
        count = counts[ends] - counts[starts]
        usable = count >= 0.9 * width
        maps = np.full(len(starts), np.nan)
        maps[usable] = (sums[ends[usable]] - sums[starts[usable]]) / count[usable]
        times = ends / FS
        out["last2"] = maps[-1]
        if usable.sum() < 10:
            return out
        t, m = times[usable], maps[usable]
        recent = usable & (times >= 15)
        early = usable & (times <= 10)
        last10 = usable & (times >= 10)
        slope = _slope(t, m)
        recent_slope = _slope(times[recent], maps[recent])
        intercept = _median(m - slope * t)
        residual = m - (intercept + slope * t)
        out.update(
            min2=float(np.min(m)), max2=float(np.max(m)),
            slope20=float(np.clip(slope, -5, 5)),
            slope5=float(np.clip(recent_slope, -5, 5)),
            slope_change=float(np.clip(recent_slope - _slope(times[early], maps[early]), -5, 5)),
            residual_mad=_median(np.abs(residual - _median(residual))),
            fraction65=float(np.mean(m < 65)), fraction70=float(np.mean(m < 70)),
            last5_fraction70=float(np.mean(maps[recent] < 70)) if recent.sum() >= 3 else np.nan,
            # Each step spans 0.5 seconds.
            longest70=max(0, _longest_run(usable & (maps < 70)) - 1) * step / FS,
        )
        if usable[-1]:
            # Measure the final uninterrupted run below 65 mmHg.
            below65 = usable & (maps < 65)
            breaks = np.flatnonzero(~below65)
            run_start = int(breaks[-1] + 1) if len(breaks) else 0
            out["terminal65"] = max(0, len(maps) - 1 - run_start) * step / FS
        if last10.sum() >= 3:
            out["rebound"] = float(np.maximum(0, maps[-1] - np.percentile(maps[last10], 10)))
        adjacent = usable[:-1] & usable[1:]
        if adjacent.any():
            out["up_fraction"] = float(np.mean(np.diff(maps)[adjacent] > 0.25))
            deficit = np.maximum(65 - maps, 0)
            out["deficit65"] = float(np.mean((deficit[:-1][adjacent] + deficit[1:][adjacent]) / 2))
        return out

    @cached_property
    def arterial_pulses(self):
        return _pulses(self.trace(0), arterial=True)

    @cached_property
    def arterial(self):
        out = _pulse_summary(self.arterial_pulses)
        out["normalized_upstroke"] = _ratio(out["dpdt"], out["amplitude"])
        return out

    @cached_property
    def context(self):
        pressure = self.pressure
        level = pressure["last5"]
        weight = 1 / (1 + np.exp(np.clip((level - 75) / 8, -40, 40)))
        return dict(
            basis55=float(np.clip((65 - level) / 10, 0, 1)),
            basis65=float(np.maximum(0, 1 - abs(level - 65) / 10)),
            basis75=float(np.maximum(0, 1 - abs(level - 75) / 10)),
            basis85=float(np.maximum(0, 1 - abs(level - 85) / 10)),
            low_slope=weight * pressure["slope5"],
            low_rebound=weight * pressure["rebound"],
            low_pp_change=weight * np.clip(self.arterial["amplitude_relative_change"], -2, 2),
        )


def _w(x):
    return x if isinstance(x, _Window) else _Window(x)


def compute_stats(x: np.ndarray, column: int = 0) -> np.ndarray:
    """Return mean, SD, skewness and excess kurtosis; NaN if unusable."""
    if column not in range(N_CHANNELS):
        raise ValueError("column must be an integer from 0 to 4")
    return _w(x).trace(column).stats.copy()


@_feature('Pressure level')
def abp_mean(x: np.ndarray) -> float:
    """Mean observed arterial pressure over 20 seconds, mmHg."""
    return float(_w(x).pressure["mean"])


@_feature('Pressure level')
def abp_last5(x: np.ndarray) -> float:
    """Mean observed arterial pressure in the final five seconds, mmHg."""
    return float(_w(x).pressure["last5"])


@_feature('Pressure level')
def abp_last2(x: np.ndarray) -> float:
    """Mean observed arterial pressure in the final two seconds, mmHg."""
    return float(_w(x).pressure["last2"])


@_feature('Pressure level')
def abp_max2(x: np.ndarray) -> float:
    """Maximum valid two-second moving mean within the input window, mmHg."""
    return float(_w(x).pressure["max2"])


@_feature('Pressure dynamics')
def abp_slope20(x: np.ndarray) -> float:
    """Median pairwise slope of two-second MAP estimates within the 20-second input, mmHg/s; clipped to +/-5."""
    return float(_w(x).pressure["slope20"])


@_feature('Pressure dynamics')
def abp_slope5(x: np.ndarray) -> float:
    """Median pairwise slope of MAP estimates ending in the last five seconds, mmHg/s; clipped to +/-5."""
    return float(_w(x).pressure["slope5"])


@_feature('Pressure dynamics')
def abp_rebound(x: np.ndarray) -> float:
    """Positive final two-second MAP minus the recent-ten-second MAP tenth percentile, mmHg."""
    return float(_w(x).pressure["rebound"])


@_feature('Pressure dynamics')
def abp_residual_mad(x: np.ndarray) -> float:
    """Median absolute deviation of MAP residuals from a robust within-window straight line, mmHg."""
    return float(_w(x).pressure["residual_mad"])


@_feature('Pressure persistence')
def abp_fraction65(x: np.ndarray) -> float:
    """Fraction of valid two-second moving mean pressures below 65 mmHg in the observed input."""
    return float(_w(x).pressure["fraction65"])


@_feature('Arterial pulse')
def pulse_amplitude(x: np.ndarray) -> float:
    """Median systolic-minus-diastolic pulse pressure, mmHg."""
    return float(_w(x).arterial["amplitude"])


@_feature('Arterial pulse')
def pulse_dbp_change(x: np.ndarray) -> float:
    """Last-third minus first-third median diastolic foot pressure, mmHg."""
    return float(_w(x).arterial["dbp_change"])


@_feature('Arterial pulse')
def pulse_amplitude_relative_change(x: np.ndarray) -> float:
    """Last-third minus first-third median pulse pressure divided by median pulse pressure."""
    return float(_w(x).arterial["amplitude_relative_change"])


@_feature('Arterial pulse')
def pulse_hr(x: np.ndarray) -> float:
    """60 divided by median accepted arterial beat duration, beats/min."""
    return float(_w(x).arterial["hr"])


@_feature('Pressure basis')
def pressure_basis55(x: np.ndarray) -> float:
    """Fixed low-pressure ramp: clip((65 - last-five-second MAP)/10, 0, 1)."""
    return float(_w(x).context["basis55"])


@_feature('Pressure basis')
def pressure_basis65(x: np.ndarray) -> float:
    """Fixed triangular basis centered on 65 mmHg with half-width 10 mmHg."""
    return float(_w(x).context["basis65"])


@_feature('Pressure basis')
def pressure_basis75(x: np.ndarray) -> float:
    """Fixed triangular basis centered on 75 mmHg with half-width 10 mmHg."""
    return float(_w(x).context["basis75"])


@_feature('Pressure basis')
def pressure_basis85(x: np.ndarray) -> float:
    """Fixed triangular basis centered on 85 mmHg with half-width 10 mmHg."""
    return float(_w(x).context["basis85"])


@_feature('Physiological interactions')
def interaction_low_slope(x: np.ndarray) -> float:
    """Recent MAP slope times a fixed low-pressure weight sigmoid((75 - recent MAP)/8)."""
    return float(_w(x).context["low_slope"])


@_feature('Physiological interactions')
def interaction_low_rebound(x: np.ndarray) -> float:
    """Recent pressure rebound times the fixed low-pressure weight, mmHg."""
    return float(_w(x).context["low_rebound"])


@_feature('Physiological interactions')
def interaction_low_pp_change(x: np.ndarray) -> float:
    """Relative pulse-pressure change clipped to +/-2, times the fixed low-pressure weight."""
    return float(_w(x).context["low_pp_change"])


@_feature('Pressure persistence')
def abp_terminal65(x: np.ndarray) -> float:
    """Duration of the final run of two-second MAP estimates below 65 mmHg."""
    return float(_w(x).pressure["terminal65"])


def _beat_summary(x):
    window = _w(x)
    if hasattr(window, "_comparison_beat_summary"):
        return window._comparison_beat_summary
    names = ("last5", "slope20", "slope5", "change5", "residual_mad",
             "upper_margin65", "above65_fraction", "terminal65")
    out = dict.fromkeys(names, np.nan)
    window._comparison_beat_summary = out
    beats = window.arterial_pulses
    if beats["quality"] < 0.8 or len(beats["map"]) < 5:
        return out

    values = beats["map"]
    duration = beats["duration"]
    starts = beats["feet"] / FS
    ends = starts + duration
    centers = starts + duration / 2
    sequence = beats["sequence"]
    if not np.isfinite(values).all():
        return out

    slope = _slope(centers, values)
    intercept = _median(values - slope * centers)
    residual = values - (intercept + slope * centers)
    out["slope20"] = float(np.clip(slope, -5, 5))
    out["residual_mad"] = _median(
        np.abs(residual - _median(residual)))

    # Recent features need a complete beat in the final 2.5 seconds.
    if ends[-1] < 17.5:
        return out
    recent5 = ends >= 15
    recent10 = ends >= 10
    early5 = ends <= 5
    if recent5.sum() >= 2:
        out["last5"] = _median(values[recent5])
        out["slope5"] = float(np.clip(
            _slope(centers[recent5], values[recent5]), -5, 5))
        if early5.sum() >= 2:
            out["change5"] = out["last5"] - _median(values[early5])
    if recent10.sum() >= 3:
        out["upper_margin65"] = float(np.percentile(values[recent10], 90) - 65)
        out["above65_fraction"] = float(np.mean(values[recent10] >= 65))

    # Stop the final low-pressure run at a normal or rejected beat.
    terminal = 0.0
    for i in range(len(values) - 1, -1, -1):
        if values[i] >= 65:
            break
        if i < len(values) - 1 and sequence[i + 1] != sequence[i] + 1:
            break
        terminal += duration[i]
    out["terminal65"] = float(terminal)
    return out


@_feature('Beat mean pressure')
def beat_map_last5(x):
    """Median mean pressure of complete beats ending in seconds 15..20, mmHg."""
    return float(_beat_summary(x)["last5"])


@_feature('Beat mean pressure')
def beat_map_slope20(x):
    """Robust slope across complete beat means, mmHg/s, bounded to +/-5."""
    return float(_beat_summary(x)["slope20"])


@_feature('Beat mean pressure')
def beat_map_slope5(x):
    """Robust slope of complete beats ending in seconds 15..20, mmHg/s."""
    return float(_beat_summary(x)["slope5"])


@_feature('Beat mean pressure')
def beat_map_change5(x):
    """Recent-five-second minus early-five-second median beat MAP, mmHg."""
    return float(_beat_summary(x)["change5"])


@_feature('Beat mean pressure')
def beat_map_residual_mad(x):
    """MAD of beat mean pressure after a robust linear trend is removed, mmHg."""
    return float(_beat_summary(x)["residual_mad"])


@_feature('Beat mean pressure')
def beat_map_upper_margin65(x):
    """90th percentile of recent-ten-second beat MAP minus 65, mmHg."""
    return float(_beat_summary(x)["upper_margin65"])


@_feature('Beat mean pressure')
def beat_map_above65_fraction(x):
    """Fraction of complete beats ending in seconds 10..20 with MAP >=65."""
    return float(_beat_summary(x)["above65_fraction"])


@_feature('Beat mean pressure')
def beat_map_terminal65(x):
    """Duration of consecutive complete low-MAP beats ending most recently, s."""
    return float(_beat_summary(x)["terminal65"])


# Output column order.
FEATURE_NAMES = (
    'abp_mean',
    'abp_last5',
    'abp_last2',
    'abp_max2',
    'abp_slope20',
    'abp_slope5',
    'abp_rebound',
    'abp_residual_mad',
    'abp_fraction65',
    'abp_terminal65',
    'pulse_amplitude',
    'pulse_dbp_change',
    'pulse_amplitude_relative_change',
    'pulse_hr',
    'pressure_basis55',
    'pressure_basis65',
    'pressure_basis75',
    'pressure_basis85',
    'interaction_low_slope',
    'interaction_low_rebound',
    'interaction_low_pp_change',
    'beat_map_last5',
    'beat_map_slope20',
    'beat_map_slope5',
    'beat_map_change5',
    'beat_map_residual_mad',
    'beat_map_upper_margin65',
    'beat_map_above65_fraction',
    'beat_map_terminal65',
)
FEATURE_FUNCTIONS = tuple(globals()[name] for name in FEATURE_NAMES)
FEATURE_GROUPS = tuple(function.feature_group for function in FEATURE_FUNCTIONS)
assert len(FEATURE_NAMES) == 29 and len(set(FEATURE_NAMES)) == 29


def get_feature_names() -> list[str]:
    """Return the fixed output column names in their exact extraction order."""
    return list(FEATURE_NAMES)


def compute_features(x: np.ndarray) -> np.ndarray:
    """Return 29 features for one (5000, 5) window; missing values are NaN."""
    window = _Window(x)
    output = np.array([function(window) for function in FEATURE_FUNCTIONS], dtype=np.float64)
    output[~np.isfinite(output)] = np.nan
    return output


def prepare_data(x: np.ndarray) -> np.ndarray:
    """Convert (samples, 5000, 5) input to (samples, 29) features."""
    if not hasattr(x, "shape"):
        x = np.asarray(x)
    if x.ndim != 3 or x.shape[1:] != (N_SAMPLES, N_CHANNELS):
        raise ValueError(f"Expected (samples, 5000, 5); received {x.shape}.")
    output = np.empty((len(x), len(FEATURE_NAMES)), dtype=np.float64)
    if len(x) >= 500:
        print(f"{FEATURE_VERSION}: extracting {len(FEATURE_NAMES)} features from {len(x):,} windows...", flush=True)
    for i in range(len(x)):
        output[i] = compute_features(x[i])
        if len(x) >= 500 and ((i + 1) % 1000 == 0 or i + 1 == len(x)):
            print(f"  features: {i + 1:,}/{len(x):,}", flush=True)
    return output


if __name__ == "__main__":
    print(f"{FEATURE_VERSION}: {len(FEATURE_NAMES)} handcrafted features")
    print("Retrain with python train.py before using python test.py.")
