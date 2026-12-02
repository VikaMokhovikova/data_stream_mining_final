"""Stream construction shared by the main notebook and tests/.

The label at hour t uses the temperature at t; every predictor uses data up to t-1 only.
"""
import numpy as np
import pandas as pd

LOCAL_TZ = 'Europe/Lisbon'
SHIFT_START, SHIFT_END = 8, 18  # Inclusive start, exclusive end.
RAW_VARIABLES = [
    'temperature_2m', 'relative_humidity_2m',
    'precipitation', 'wind_speed_10m',
]
# T(t-1) - q(month of t): the previous-hour temperature relative to the target month's
# frozen warm-up threshold. The month of t is known in advance and q is fixed before replay.
MONTH_GAP_FEATURE = 'lag1_temperature_minus_month_threshold'
REP_A = [f'lag1_{variable}' for variable in RAW_VARIABLES] + [MONTH_GAP_FEATURE]
REP_B = REP_A + [
    'temperature_change_1h',
    'temperature_mean_6h',
    'temperature_std_6h',
    'humidity_mean_6h',
    'rainy_hours_24h',
    'shift_hour_sin',
    'shift_hour_cos',
]
assert len(REP_A) == 5 and len(REP_B) == 12
assert 'temperature_2m' not in REP_A + REP_B
assert len(set(REP_B)) == len(REP_B)


def shift_mask(timestamps):
    local = timestamps.tz_convert(LOCAL_TZ)
    return (local.weekday < 5) & (local.hour >= SHIFT_START) & (local.hour < SHIFT_END)


def construct_stream(frame, monthly_thresholds):
    """Build a target at t and predictors from data available strictly before t."""
    out = pd.DataFrame(index=frame.index)
    local = frame.index.tz_convert(LOCAL_TZ)
    out['local_date'] = local.date
    out['local_month'] = local.month
    out['local_hour'] = local.hour
    out['eligible_shift'] = shift_mask(frame.index)

    temperature = frame['temperature_2m']
    threshold_at_t = out['local_month'].map(monthly_thresholds)
    target = temperature.ge(threshold_at_t).astype('Int64')
    out['y_event'] = target.where(temperature.notna(), pd.NA)

    # shift(1) means the latest weather information is at t-1.
    for variable in RAW_VARIABLES:
        out[f'lag1_{variable}'] = frame[variable].shift(1)
    earlier_temperature = temperature.shift(1)
    out['temperature_change_1h'] = temperature.shift(1) - temperature.shift(2)
    out['temperature_mean_6h'] = earlier_temperature.rolling(6, min_periods=4).mean()
    out['temperature_std_6h'] = earlier_temperature.rolling(6, min_periods=4).std(ddof=0)
    out['humidity_mean_6h'] = frame['relative_humidity_2m'].shift(1).rolling(
        6, min_periods=4).mean()
    observed_rain = (frame['precipitation'] >= 0.1).astype(float)
    observed_rain = observed_rain.where(frame['precipitation'].notna(), np.nan)
    out['rainy_hours_24h'] = observed_rain.shift(1).rolling(24, min_periods=18).sum()

    # Calendar features are known before the target hour begins.
    out['shift_hour_sin'] = np.sin(2 * np.pi * local.hour / 24)
    out['shift_hour_cos'] = np.cos(2 * np.pi * local.hour / 24)

    # Distance of the last observed temperature from the target month's threshold.
    out[MONTH_GAP_FEATURE] = earlier_temperature - threshold_at_t
    return out
