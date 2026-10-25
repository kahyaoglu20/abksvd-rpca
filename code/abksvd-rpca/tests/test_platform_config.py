"""Governor, device profiles, telemetry, configuration and the plugin registry."""
import pytest

from abksvd.config import Config, ConfigError
from abksvd.platform import Governor, GovernorConfig, SimulatedThermal, builtin_profiles, load_profile
from abksvd.registry import MODELS, SOURCES, Registry


def test_governor_steps_down_under_load_and_recovers_with_hysteresis():
    gov = Governor(GovernorConfig(down_frames=3, up_hold_s=1.0, cooldown_s=0.2))
    gov.set_period(30.0)
    t, msgs = 0.0, []
    for _ in range(30):                      # 45 ms per 33 ms frame: overloaded
        t += 1 / 30
        msgs.append(gov.observe(0.045, t))
    assert gov.level >= 2 and any(m and "down" in m for m in msgs)
    held = gov.level
    for _ in range(15):                      # 75 % load: inside the hysteresis band, no change
        t += 1 / 30
        gov.observe(0.025, t)
    assert gov.level == held
    for _ in range(200):                     # light load for a while: climbs back
        t += 1 / 30
        gov.observe(0.005, t)
    assert gov.level == 0


def test_governor_reacts_to_temperature_and_respects_pinning():
    gov = Governor(GovernorConfig(throttle_c=80.0, resume_c=70.0, cooldown_s=0.0))
    gov.set_period(0.0)                      # offline: only thermal control applies
    assert gov.observe(0.001, 1.0, temp_c=85.0) is not None and gov.level == 1
    gov.pin(0)
    assert gov.observe(0.001, 2.0, temp_c=95.0) is None and gov.level == 0
    gov.pin(None)
    gov.observe(0.001, 3.0, temp_c=95.0)
    assert gov.level == 1


def test_simulated_thermal_reaches_its_steady_state():
    th = SimulatedThermal(ambient_c=30, p_idle_w=2, p_max_w=9, r_c_per_w=7, tau_s=10)
    for _ in range(600):
        th.step(1.0, 0.5)
    assert abs(th.temp - (30 + 9 * 7)) < 0.5


def test_builtin_profiles_parse_and_are_consistent():
    profiles = builtin_profiles()
    assert {"generic", "raspberry-pi-5", "jetson-orin", "rockchip-rk3588"} <= set(profiles)
    for p in profiles.values():
        assert p.resume_c < p.throttle_c and p.levels and p.max_pixels >= 1000
    assert load_profile("raspberry-pi-5").levels[-1].frame_stride == 2
    with pytest.raises(KeyError):
        load_profile("toaster")


def test_config_overrides_nested_defaults_and_suggestions():
    cfg = Config.load(None, ['source.params={scenario="clutter"}', "detect.pfa=1e-5", "track.n_init=4",
                             'ai.model="simulated"', "ai.enabled=true"])
    assert cfg.source.kind == "synthetic.camera" and cfg.source.params["scenario"] == "clutter"
    assert cfg.detect == {"pfa": 1e-5} and cfg.track.n_init == 4 and cfg.ai.model.kind == "simulated"
    with pytest.raises(ConfigError, match="did you mean 'forgetting'"):
        Config.load(None, ["background.forgeting=0.9"])
    with pytest.raises(ConfigError, match="detect.pfx"):
        Config.load(None, ["detect.pfx=0.1"])
    with pytest.raises(ValueError):
        Config.load(None, ["detect.pfa=2.0"])
    with pytest.raises(ConfigError, match="no ai.model"):
        Config.load(None, ["ai.enabled=true"])


def test_config_file_round_trip(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('[source]\nkind = "synthetic.radar"\n[source.params]\nframes = 5\n[governor]\ntarget_fps = 12\n')
    cfg = Config.load(str(f), ["governor.target_fps=15"])
    assert cfg.source.kind == "synthetic.radar" and cfg.source.params == {"frames": 5}
    assert cfg.governor.target_fps == 15


def test_registry_suggests_and_reports_availability():
    reg = Registry("thing", "abksvd.tests.nothing")

    @reg.register("alpha")
    class Alpha:
        @classmethod
        def available(cls):
            return False, "needs a driver"

    with pytest.raises(KeyError, match="did you mean 'alpha'"):
        reg.get("alpah")
    (info,) = reg.describe()
    assert not info.available and info.reason == "needs a driver"
    with pytest.raises(ValueError):
        reg.add("alpha", object)
    import abksvd.perception  # noqa: F401
    import abksvd.sensors  # noqa: F401
    assert {"synthetic.camera", "synthetic.radar", "synthetic.lidar", "video", "images", "npy"} <= set(SOURCES.names())
    assert {"onnx", "simulated"} <= set(MODELS.names())


def test_paper_verifier_config_keeps_the_frozen_front_end():
    import pathlib
    from abksvd.config import read_file
    root = pathlib.Path(__file__).resolve().parents[1] / "configs"
    base, ver = read_file(str(root / "paper.toml")), read_file(str(root / "paper_verifier.toml"))
    for section in ("background", "detect", "device"):
        assert ver[section] == base[section], section
    assert ver["realtime"] == base["realtime"]
    assert ver["ai"]["enabled"] is True and ver["ai"]["scheduler"]["learn_costs"] is False
