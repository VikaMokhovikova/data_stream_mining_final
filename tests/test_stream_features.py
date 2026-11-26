"""Leakage test: changing the weather at hour t changes the label, never the predictors X(t).

Run with `python -m pytest tests` or `python tests/test_stream_features.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from stream_features import REP_B, construct_stream  # noqa: E402


def test_current_temperature_changes_label_not_predictors():
    times = pd.date_range('2024-06-01', periods=100, freq='h', tz='UTC')
    fixture = pd.DataFrame({
        'temperature_2m': 20 + np.sin(np.arange(100) / 6),
        'relative_humidity_2m': 55 + np.cos(np.arange(100) / 5),
        'precipitation': np.zeros(100),
        'wind_speed_10m': np.full(100, 7.0),
    }, index=times)
    thresholds = pd.Series(20.5, index=range(1, 13))
    original = construct_stream(fixture, thresholds)

    modified_fixture = fixture.copy()
    modified_fixture.loc[times[70], 'temperature_2m'] = 65.0
    modified = construct_stream(modified_fixture, thresholds)

    pd.testing.assert_frame_equal(original[REP_B].iloc[70:71], modified[REP_B].iloc[70:71])
    assert original.loc[times[70], 'y_event'] != modified.loc[times[70], 'y_event']
    assert original.loc[times[70], 'lag1_temperature_2m'] == fixture.loc[times[69], 'temperature_2m']


if __name__ == '__main__':
    test_current_temperature_changes_label_not_predictors()
    print('PASS')
