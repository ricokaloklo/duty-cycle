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
    assert set(gen.network.disturbances) == {"earthquakes", "maintenance"}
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


def test_network_condition_couples_detectors(fake_templates):
    # A shared condition makes the daily duty factors of two detectors correlate while
    # keeping each detector's long-run duty factor
    days = 400
    kwargs = dict(start_gps=1368195220, duration_days=days, dt_seconds=300, earthquakes=False,
                  maintenance=False, common_cause={})
    plain = generate.NetworkGenerator({"H1": "fake_X1", "L1": "fake_X1"}, **kwargs)
    cond = generate.NetworkGenerator(
        {"H1": "fake_X1", "L1": "fake_X1"}, **kwargs,
        conditions={"net": dict(detectors=["H1", "L1"], scale_good_days=6.0, scale_bad_days=3.0, shape=1.0,
                                up_factor_bad=0.1, down_factor_bad=10.0)},
    )
    assert "net" in cond.network.disturbances

    def stats(gen, seed):
        out = gen.sample(seed=seed)
        daily = {d: (out[d] == _UP).reshape(days, -1).mean(1) for d in ("H1", "L1")}
        return np.mean(out["H1"] == _UP), np.corrcoef(daily["H1"], daily["L1"])[0, 1]

    df0, r0 = np.mean([stats(plain, s) for s in range(3)], axis=0)
    df1, r1 = np.mean([stats(cond, s) for s in range(3)], axis=0)
    assert abs(r0) < 0.1 and r1 > 0.3
    assert abs(df1 - df0) < 0.03
    # Parameters can be overridden per realization, and must all be given
    weak = cond.sample(seed=1, conditions={"net": {"up_factor_bad": 1.0, "down_factor_bad": 1.0}})
    assert len(weak["H1"]) == days * 288
    with pytest.raises(ValueError, match="no value"):
        generate.NetworkGenerator({"H1": "fake_X1"}, **kwargs, conditions={"c": dict(detectors=["H1"])}).sample(seed=1)
    with pytest.raises(ValueError, match="unknown detectors"):
        generate.NetworkGenerator({"H1": "fake_X1"}, **kwargs, conditions={"c": dict(detectors=["V1"])})


def test_several_common_cause_processes(fake_templates):
    gen = generate.NetworkGenerator(
        {"H1": "fake_X1", "L1": "fake_X1", "V1": "fake_X1"}, start_gps=1368195220, duration_days=30,
        earthquakes=False, maintenance=False,
        common_cause=[{"rate_per_day": 0.5, "hit_probability": {"H1": 1.0, "V1": 1.0}},
                      {"rate_per_day": 0.5, "hit_probability": {"L1": 1.0, "V1": 1.0}}],
    )
    assert {"common_cause_1", "common_cause_2"} <= set(gen.network.disturbances)
    assert gen.network.disturbed_components["common_cause_1"] == ["H1", "V1"]
    out = gen.sample(seed=0)
    assert np.any(out["common_cause_2"] == _UP)


def test_condition_preset(fake_templates, tmp_path, monkeypatch):
    cdir = tmp_path / "conditions"
    cdir.mkdir()
    keys = generate.NetworkGenerator.CONDITION_KEYS
    rows = [{**{f"net:{k}": v for k, v in zip(keys, (8.0, 3.0, 1.0, 0.2, 5.0))},
             **{f"c_H1:{k}": v for k, v in zip(keys, (20.0, s, 1.0, 0.5, 2.0))}} for s in (2.0, 4.0)]
    pd.DataFrame(rows).to_csv(cdir / "p.csv", index=False)
    json.dump({"p": {"file": "p.csv", "conditions": {"net": ["H1", "L1", "V1"], "c_H1": ["H1"], "c_V1": ["V1"]}}},
              open(cdir / "index.json", "w"))
    monkeypatch.setattr(generate, "CONDITION_DIR", cdir)
    assert generate.available_condition_presets() == ["p"]
    gen = generate.NetworkGenerator({"H1": "fake_X1", "L1": "fake_X1"}, start_gps=1368195220, duration_days=20,
                                    earthquakes=False, maintenance=False, conditions="p")
    # V1 is not in the network: its condition is dropped and the network condition covers H1 and L1
    assert set(gen.conditions) == {"net", "c_H1"}
    assert gen.network.disturbed_components["net"] == ["H1", "L1"]
    names = gen.network.param_names
    values = dict(zip(names, gen.draw_parameters(np.random.default_rng(0))))
    assert values["scale_down^c_H1"] in (2.0, 4.0) and values["up_factor_bad^net"] == 0.2
    values = dict(zip(names, gen.draw_parameters(np.random.default_rng(0), conditions={"net": {"up_factor_bad": 0.7}})))
    assert values["up_factor_bad^net"] == 0.7
    assert len(gen.sample(seed=1)["H1"]) == 20 * 1440


def test_joint_condition_preset(fake_templates, tmp_path, monkeypatch):
    """Presets fitted jointly with the templates carry the template parameters of each sample."""
    cdir = tmp_path / "conditions"
    cdir.mkdir()
    keys = generate.NetworkGenerator.CONDITION_KEYS
    tmpl = pd.read_csv(fake_templates / "fake_X1.csv").iloc[0]
    rows = []
    for k, s in enumerate((2.0, 4.0)):
        rows.append({**{f"net:{c}": v for c, v in zip(keys, (8.0, s, 1.0, 0.2, 5.0))},
                     **{f"H1:{p}": (100.0 + k if p == "scale_up" else v) for p, v in tmpl.items()}})
    pd.DataFrame(rows).to_csv(cdir / "j.csv", index=False)
    json.dump({"j": {"file": "j.csv", "conditions": {"net": ["H1", "L1"]}, "templates": {"H1": "fake_X1"}}},
              open(cdir / "index.json", "w"))
    monkeypatch.setattr(generate, "CONDITION_DIR", cdir)
    gen = generate.NetworkGenerator({"H1": "fake_X1", "L1": "fake_X1"}, start_gps=1368195220, duration_days=20,
                                    earthquakes=False, maintenance=False, conditions="j")
    assert gen.joint_template_detectors == ["H1"]
    for seed in range(6):
        v = dict(zip(gen.network.param_names, gen.draw_parameters(np.random.default_rng(seed))))
        # H1's template and the conditions come from the same row; L1 draws from its own template
        assert v["scale_up^H1"] * 24 == pytest.approx(100.0 + (v["scale_down^net"] == 4.0))
        assert v["scale_up^L1"] * 24 < 10
    # Without the preset's detector on its template, no template columns are used
    assert generate.NetworkGenerator({"L1": "fake_X1"}, start_gps=1368195220, duration_days=20, earthquakes=False,
                                     maintenance=False, conditions="j").joint_template_detectors == []


def fixed_episode_model(lead_h=1.0, overlap_h=6.0):
    """An episode model with (nearly) fixed times: H1 first, L1 after lead_h, overlap overlap_h, H1 ends last
    after 1 h more (min_overlap_h 0)."""
    tiny = 1e-6
    return {"first_p": {"H1": 1.0, "L1": 0.0}, "last_p": {"H1": 1.0, "L1": 0.0},
            "lead_ln_h": [np.log(lead_h), tiny], "overlap_ln_h": [np.log(overlap_h), tiny], "tail_ln_h": [0.0, tiny]}


def test_shared_outages_switch_and_roles(fake_templates):
    from duty_cycle import _DOWN
    spec = {"rate_per_day": 0.5, "detectors": ["H1", "L1"], "min_overlap_h": 0.0, "episode_model": fixed_episode_model()}
    off = generate.NetworkGenerator({"H1": "fake_X1", "L1": "fake_X1"}, start_gps=1368195220, duration_days=30)
    assert "shared_outages" not in off.network.disturbances
    on = generate.NetworkGenerator({"H1": "fake_X1", "L1": "fake_X1"}, start_gps=1368195220, duration_days=30,
                                   shared_outages=spec, earthquakes=False, maintenance=False)
    out = on.sample(seed=3)
    starts = np.flatnonzero(out["shared_outages"] == _UP)
    assert len(starts) > 5
    for i in starts[:3]:
        # H1 down for 1 + 6 + 1 = 8 h from the event, L1 for 6 h from an hour later
        assert np.all(out["H1"][i:i + 480] == _DOWN) and np.all(out["L1"][i + 60:i + 420] == _DOWN)
    # Future detectors follow the roles they are mapped to
    fut = generate.NetworkGenerator({"E1": "fake_X1", "E2": "fake_X1"}, start_gps=1368195220, duration_days=30,
                                    coordinates={"E1": {"latitude": 50.0, "longitude": 6.0},
                                                 "E2": {"latitude": 40.0, "longitude": 9.0}},
                                    earthquakes=False, maintenance_schedule={"E1": None, "E2": None},
                                    shared_outages={**spec, "detectors": {"E1": "H1", "E2": "L1"}})
    assert fut.network.disturbed_components["shared_outages"] == ["E1", "E2"]
    with pytest.raises(ValueError):
        generate.NetworkGenerator({"H1": "fake_X1", "L1": "fake_X1"}, start_gps=1368195220, duration_days=30,
                                  shared_outages={"rate_per_day": 0.5, "detectors": ["H1", "L1"], "episodes": []})


def test_shared_outage_episode_model():
    from duty_cycle.simulate_external import SharedOutages
    p = generate.load_shared_outages("ligo")
    sh = SharedOutages(nmax=10, random_seed=1, roles={"H1": "H1", "L1": "L1"}, model=p["episode_model"],
                       min_overlap_h=p["min_overlap_h"])
    eps = [sh.draw_episode() for _ in range(5000)]
    over = [min(e["H1"][0] + e["H1"][1], e["L1"][0] + e["L1"][1]) - max(e["H1"][0], e["L1"][0]) for e in eps]
    assert min(over) >= p["min_overlap_h"] - 1e-9          # every episode overlaps at least min_overlap_h
    first_l1 = np.mean([e["L1"][0] == 0.0 for e in eps])
    assert first_l1 == pytest.approx(p["episode_model"]["first_p"]["L1"], abs=0.03)
    sh.dt = 60.0 / 86400
    eff = sh.event_effects({"H1": None, "L1": None, "V1": None})
    assert set(eff) == {"H1", "L1"} and all(len(v) == 1 and v[0][2] == _UP for v in eff.values())


def test_shared_outage_presets():
    names = generate.available_shared_outage_presets()
    assert "ligo" in names and "o4a" in names
    p = generate.load_shared_outages("ligo")
    assert p["rate_per_day"] > 0 and set(p["episode_model"]["first_p"]) == {"H1", "L1"}


def test_work_hours_clock(fake_templates):
    from duty_cycle import _DOWN
    from duty_cycle.work_hours import LocalTimeGrid, local_time
    # Local time: GPS 1356566418 is 2023-01-01 00:00 UTC, a Sunday; 16:00 PST on Dec 31
    hour, weekday = local_time([1356566418.0], "America/Los_Angeles")
    assert abs(hour[0] - 16.0) < 1e-6 and weekday[0] == 5
    g = LocalTimeGrid(1356566418.0, 600.0, 6 * 24 * 14, "America/Chicago")
    m = g.rates(8.0, 17.0, 0.2, 1.0)
    assert abs(m.mean() - 1.0) < 1e-12 and np.isclose(m.max() / m.min(), 5.0)
    days = 140
    kwargs = dict(start_gps=1356566418.0, duration_days=days, dt_seconds=300, earthquakes=False,
                  maintenance=False, common_cause={})
    wh = {"H1": {"start_hour": 8.0, "end_hour": 17.0, "up_work": 3.0, "up_weekend": 1.0, "down_work": 0.05,
                 "down_weekend": 1.0}}
    gen = generate.NetworkGenerator({"H1": "fake_X1"}, **kwargs, work_hours=wh)
    plain = generate.NetworkGenerator({"H1": "fake_X1"}, **kwargs)
    hours, wd = local_time(1356566418.0 + 300.0 * np.arange(days * 288), "America/Los_Angeles")
    work = (wd < 5) & (hours >= 8) & (hours < 17)
    outs = [gen.sample(seed=s)["H1"] for s in range(3)]
    base = [plain.sample(seed=s)["H1"] for s in range(3)]
    down_work = np.mean([np.mean(o[work] == _DOWN) for o in outs])
    down_night = np.mean([np.mean(o[~work] == _DOWN) for o in outs])
    # Outages are held through working hours, and the detector recovers outside them
    assert down_work > down_night + 0.2
    assert abs(np.mean([np.mean(b[work] == _DOWN) for b in base]) - np.mean([np.mean(b[~work] == _DOWN) for b in base])) < 0.05
    with pytest.raises(ValueError, match="no value"):
        generate.NetworkGenerator({"H1": "fake_X1"}, **kwargs, work_hours={"H1": {}}).sample(seed=1)
    assert len(gen.sample_segments(seed=1, work_hours={"H1": {"down_work": 1.0}})["H1"]) > 0


def test_earthquake_catalog_by_run_name(fake_templates):
    gen = generate.NetworkGenerator({"H1": "fake_X1"}, start_gps=1396796418, duration_days=10, maintenance=False,
                                    earthquake_catalog="o4b")
    path = generate.CATALOG_DIR / "o4b_M5.csv"
    assert gen.earthquake_rate_per_day == pytest.approx(generate._catalog_rate_per_day(str(path)))
