"""The VULCAN 2 end-of-run plots (`use_plot_end`, `use_plot_evo`) write their figures from a run's state."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def test_plot_end_and_evo_write_their_figures(tmp_path):
    pytest.importorskip("matplotlib", reason="the plots need the `plot` extra")
    from vulcan3 import make_config
    from vulcan3.legacy_io import Output, species

    nz, n_snap = 12, 5
    cfg = make_config(plot_dir=f"{tmp_path}/plot/", output_dir=f"{tmp_path}/out/")
    ymix = np.logspace(-8, -3, nz)[:, None] * np.ones(len(species))
    n_0 = np.full(nz, 1.0e18)
    rs = SimpleNamespace(
        atm=SimpleNamespace(pco=np.logspace(9, 1, nz), n_0=n_0),  # 1e3 to 1e-5 bar, dyne/cm^2
        step=SimpleNamespace(
            ymix=ymix,
            t_evo=np.logspace(0, 4, n_snap),
            y_evo=np.logspace(0, 2, n_snap)[:, None, None] * (ymix * n_0[:, None]),  # each species grows in time
        ),
    )
    out = Output(cfg=cfg)
    out.plot_end(rs)
    out.plot_evo(rs)
    for name in ("mix.png", "evo.png"):
        assert (tmp_path / "plot" / name).stat().st_size > 0


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive:UserWarning")
def test_plot_live_draws_plot_spec_and_saturation(monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot", reason="the plots need the `plot` extra")
    plt.switch_backend("Agg")  # headless: plot_live opens a window otherwise
    from vulcan3 import make_config
    from vulcan3.legacy_io import Output, species

    nz = 12
    cfg = make_config(use_condense=True, condense_sp=["H2O"])
    ymix = np.logspace(-8, -3, nz)[:, None] * np.ones(len(species))
    drawn = {}

    def pause(_interval):  # read the window before plot_live clears it
        ax = plt.gca()
        drawn.update(labels=[line.get_label() for line in ax.lines], title=ax.get_title())

    monkeypatch.setattr(plt, "pause", pause)
    Output(cfg=cfg).plot_live(ymix, np.logspace(9, 1, nz), {"H2O": np.full(nz, 1e-4)}, 30, 1.5e3)
    assert drawn["labels"][:2] == ["H2O", "H2O sat"]
    assert drawn["labels"][2:] == list(cfg.plot_spec[1:])
    assert drawn["title"] == "30 steps and 1.50e+03 s"
    plt.close("all")


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive:UserWarning")
def test_live_plot_redraws_on_its_cadence_without_moving_the_run(monkeypatch):
    pytest.importorskip("matplotlib", reason="the plots need the `plot` extra")
    from _helpers import set_cfg

    from vulcan3 import legacy_io, op_jax, outer_loop
    from vulcan3.state import RunState

    counts = []
    # plot_live(self, ymix, pco, sat_mix, count, t): record the count
    monkeypatch.setattr(legacy_io.Output, "plot_live", lambda *args: counts.append(args[4]))
    cfg = set_cfg(count_max=25, count_min=1, use_print_prog=False, use_live_plot=False, live_plot_frq=10)
    integ = outer_loop.OuterLoop(op_jax.Ros2JAX(), legacy_io.Output())
    ref = integ(RunState.with_pre_loop_setup(cfg), chunk=4)
    assert counts == []
    cfg.use_live_plot = True
    got = integ(RunState.with_pre_loop_setup(cfg), chunk=4)
    assert counts == [12, 20]  # the first chunk end past each multiple of 10
    assert int(got.params.count) == int(ref.params.count)
    np.testing.assert_array_equal(np.asarray(got.step.y), np.asarray(ref.step.y))
