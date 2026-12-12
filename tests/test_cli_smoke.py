"""Smoke-test the production console entry point `cli.cli_main`.

The console entry point, run end to end on HD189 with a tiny step cap,
writes a schema-correct `.vul` and exits with status 1, because the run stopped on the cap.

The CLI loads its config by name/path (`load_config`), so the tiny-cap overrides
are delivered through a real resolved YAML written to the temp dir, and
`cli_main` is driven with an explicit argv (never the ambient pytest `sys.argv`).
The run happens in a temporary cwd so no `output/` artifacts leak.
"""

from __future__ import annotations

import os
import pickle
import tempfile
from pathlib import Path

import pytest


@pytest.mark.strict_isolation
def test_cli_main_produces_vul(capsys):
    from vulcan3 import cli
    from vulcan3.config import dump_config, load_config

    overrides = {
        "count_max": 3,
        "count_min": 4,
        "trun_min": 1e22,
        "runtime": 1e22,
        "use_print_prog": False,
        "save_evolution": False,
        "output_dir": "output/",
    }
    cfg = load_config("default")
    for k, v in overrides.items():
        setattr(cfg, k, v)

    cwd0 = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="vj_cli_smoke_") as tmp:
        try:
            os.chdir(tmp)
            (Path(tmp) / "output").mkdir(exist_ok=True)
            cfg_path = Path(tmp) / "cli_smoke.yaml"
            dump_config(cfg, cfg_path)

            with pytest.raises(SystemExit) as stopped:
                cli.cli_main(["--config", str(cfg_path)])
            assert stopped.value.code == 1  # capped, not converged
            assert "did not converge: it reached `count_max`" in capsys.readouterr().out

            out = Path(tmp) / cfg.output_dir / cfg.out_name
            assert out.is_file(), f"CLI did not write {out}"
            with out.open("rb") as handle:
                data = pickle.load(handle)
            # Public .vul schema: three top-level dicts.
            assert {"variable", "atm", "parameter"}.issubset(data.keys())
            assert "y" in data["variable"]
            assert "ymix" in data["variable"]
            assert data["variable"]["y"].shape == data["variable"]["ymix"].shape
            assert "Tco" in data["atm"]
            assert "pco" in data["atm"]
            assert "count" in data["parameter"]
        finally:
            os.chdir(cwd0)


def test_frozen_knob_mismatch_flags_only_non_default_networks():
    """`network`/`atom_list`/`com_file` drive the relaunch; nothing else does.

    A false negative silently runs a config against the wrong network; a false
    positive sends the CLI into a relaunch it cannot resolve.
    """
    from vulcan3 import cli
    from vulcan3.config import load_config

    # Same NCHO network as the import-frozen default -> no relaunch.
    for name in ("default", "HD189", "HD209"):
        assert cli._frozen_knob_mismatch(load_config(name)) == {}, name

    # Sulfur networks differ in both network and atom_list.
    w39b = cli._frozen_knob_mismatch(load_config("W39b"))
    assert w39b == {
        "VULCAN3_NETWORK": "thermo/SNCHO_photo_network_2025.txt",
        "VULCAN3_ATOM_LIST": "H,O,C,N,S",
    }

    # A knob that is not import-frozen must never trigger a relaunch.
    assert cli._frozen_knob_mismatch(load_config("default", nz=77, count_max=5)) == {}


def test_relaunch_sets_env_and_refuses_to_loop(monkeypatch):
    """The relaunch passes the mismatch through the env and re-runs the config."""
    from vulcan3 import cli
    from vulcan3.config import load_config

    captured = {}

    def fake_execve(path, argv, env):
        captured.update(path=path, argv=argv, env=env)
        raise SystemExit(0)  # execve never returns

    monkeypatch.setattr(cli.os, "execve", fake_execve)
    monkeypatch.delenv(cli._RELAUNCH_GUARD, raising=False)

    with pytest.raises(SystemExit):
        cli._relaunch_for_frozen_knobs(load_config("W39b"), "W39b")

    assert captured["env"]["VULCAN3_NETWORK"] == "thermo/SNCHO_photo_network_2025.txt"
    assert captured["env"]["VULCAN3_ATOM_LIST"] == "H,O,C,N,S"
    assert captured["env"][cli._RELAUNCH_GUARD] == "1"
    assert captured["argv"][-2:] == ["--config", "W39b"]

    # A matching config returns without touching execve.
    captured.clear()
    cli._relaunch_for_frozen_knobs(load_config("default"), "default")
    assert captured == {}

    # Already relaunched and still mismatched: raise rather than loop.
    monkeypatch.setenv(cli._RELAUNCH_GUARD, "1")
    with pytest.raises(RuntimeError, match="after a relaunch"):
        cli._relaunch_for_frozen_knobs(load_config("W39b"), "W39b")


@pytest.mark.strict_isolation
def test_a_run_that_fails_writes_no_snapshot_of_its_settings(tmp_path, monkeypatch):
    """The snapshots go beside the `.vul`; one written at the start would disagree with an older `.vul` of that name."""
    from vulcan3 import cli, outer_loop
    from vulcan3.config import dump_config, load_config

    def fail(*_args, **_kwargs):
        raise RuntimeError("the run stopped")

    monkeypatch.setattr(outer_loop.OuterLoop, "__call__", fail)
    monkeypatch.chdir(tmp_path)
    cfg_path = tmp_path / "failing.yaml"
    dump_config(load_config("default", nz=30, use_photo=False), cfg_path)
    with pytest.raises(RuntimeError, match="the run stopped"):
        cli.cli_main(["--config", str(cfg_path)])
    assert not list(tmp_path.rglob("cfg_*.txt")) + list(tmp_path.rglob("*.config.yaml"))


def test_a_failed_dump_leaves_the_previous_vul_whole(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vulcan3 import legacy_io

    def torn(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(legacy_io, "_synthesize_save_dicts", lambda *_: ({}, {}, {}))
    monkeypatch.setattr(legacy_io.pickle, "dump", torn)
    out = legacy_io.Output.__new__(legacy_io.Output)
    out._cfg = SimpleNamespace(output_dir="output/", out_name="run.vul")
    vul = tmp_path / "output" / "run.vul"
    vul.parent.mkdir()
    vul.write_bytes(b"previous run")
    with pytest.raises(OSError, match="disk full"):
        out.save_out(None, str(tmp_path))
    assert vul.read_bytes() == b"previous run"


def test_two_runs_with_one_out_name_write_separate_temporary_files(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from vulcan3 import legacy_io

    written = []

    def record(_obj, outfile, **_kwargs):
        written.append(outfile.name)

    monkeypatch.setattr(legacy_io, "_synthesize_save_dicts", lambda *_: ({}, {}, {}))
    monkeypatch.setattr(legacy_io.pickle, "dump", record)
    out = legacy_io.Output.__new__(legacy_io.Output)
    out._cfg = SimpleNamespace(output_dir="output/", out_name="run.vul")
    for pid in (101, 102):
        monkeypatch.setattr(os, "getpid", lambda pid=pid: pid)
        out.save_out(None, str(tmp_path))
    assert len(set(written)) == 2
    assert (tmp_path / "output" / "run.vul").is_file()
