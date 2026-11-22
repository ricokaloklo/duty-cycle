import json

import numpy as np
import pandas as pd
import pytest

import duty_cycle.generate as generate
from duty_cycle import _UP


@pytest.fixture
def fake_templates(tmp_path, monkeypatch):
    # Hours: locks of ~5 h and relocks of ~0.5 h with a few short dropouts
    rows = []
    rng = np.random.default_rng(0)
    for _ in range(50):
        rows.append({
            "scale_up": 5 * rng.uniform(0.9, 1.1), "shape_up_1": 1.0, "initial_deadtime_up": 0.0,
            "scale_down": 0.01, "shape_down_1": 1.0, "scale_ratio_down_2": 50.0, "shape_down_2": 1.2,
            "weight_frac_down_1": 0.2, "initial_deadtime_down": 0.0,
        })
    pd.DataFrame(rows).to_csv(tmp_path / "fake_X1.csv", index=False)
    json.dump({"fake_X1": {"file": "fake_X1.csv", "ncomponents_up": 1, "ncomponents_down": 2}},
              open(tmp_path / "index.json", "w"))
    monkeypatch.setattr(generate, "FIT_DIR", tmp_path)
    return tmp_path


def test_generator_past_network(fake_templates):
    assert generate.available_templates() == ["fake_X1"]
    gen = generate.NetworkGenerator({"H1": "fake_X1", "L1": "fake_X1"}, start_gps=1368195220,
                                    duration_days=14, dt_seconds=60)
    assert set(gen.network.disturbances) == {"earthquakes", "maintenance", "common_cause"}
    a = gen.sample(seed=3)
    b = gen.sample(seed=3)
    np.testing.assert_array_equal(a["H1"], b["H1"])
    assert len(a["H1"]) == 14 * 1440
    df = np.mean(a["H1"] == _UP)
    assert 0.6 < df < 0.98
    seg = gen.sample_segments(seed=4)
    assert seg["L1"].shape[1] == 2 and np.all(np.diff(seg["L1"], axis=1) > 0)
    assert seg["L1"][0, 0] >= 1368195220


def test_generator_future_detector_needs_site_info(fake_templates):
    with pytest.raises(KeyError, match="I1"):
        generate.NetworkGenerator({"I1": "fake_X1"}, start_gps=1368195220, duration_days=7).sample(seed=1)
    gen = generate.NetworkGenerator(
        {"I1": "fake_X1"}, start_gps=1368195220, duration_days=7,
        earthquake_response={"I1": (-1.0, 4.0, -6.0)},
        maintenance_schedule={"I1": dict(timezone="Asia/Kolkata", weekday=1, hour=8.0,
                                         lognormal_mu=2.0, lognormal_sigma=0.3)},
    )
    out = gen.sample(seed=2)
    assert "maintenance" in out and np.any(out["maintenance"] == _UP)


def test_planned_breaks(fake_templates):
    from duty_cycle import _DOWN
    start = 1368975618
    day = 86400
    breaks = [
        {"start_gps": start + 2 * day, "end_gps": start + 5 * day, "detectors": None, "restart": "down"},
        {"detectors": {"H1": [start + 8 * day, start + 9 * day]}, "restart": "up"},
    ]
    gen = generate.NetworkGenerator({"H1": "fake_X1", "L1": "fake_X1"}, start_gps=start, duration_days=12,
                                    dt_seconds=60, planned_breaks=breaks, maintenance=False, earthquakes=False)
    for seed in range(3):
        out = gen.sample(seed=seed)
        for name in ("H1", "L1"):
            assert np.all(out[name][2 * 1440:5 * 1440] == _DOWN)
            # restart "down": still DOWN right after the break
            assert out[name][5 * 1440] == _DOWN
        assert np.all(out["H1"][8 * 1440:9 * 1440] == _DOWN)
        # restart "up": observing again right after
        assert out["H1"][9 * 1440] == _UP


def test_planned_breaks_for_past_run(fake_templates):
    # The packaged O2 breaks, by run name; V1 is held DOWN until it joined on 2017-08-01
    gen = generate.NetworkGenerator({"V1": "fake_X1"}, start_gps=1164556817, duration_days=250,
                                    dt_seconds=600, planned_breaks="o2", maintenance=False, earthquakes=False)
    out = gen.sample(seed=1)
    joined = int((1185616818 - 1164556817) / 600)
    assert np.all(out["V1"][:joined - 1] == 0) and np.mean(out["V1"][joined:]) > 0.5
