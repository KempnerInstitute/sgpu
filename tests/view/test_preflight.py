import dataclasses
import sys
import types

from sgpu.view import preflight


def _scope_config(tmp_path, monkeypatch, text):
    path = tmp_path / "scope.toml"
    path.write_text(text)
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(path))
    return str(path)


def _rows():
    return dict(preflight.describe())


def test_a_complete_layer_passes_and_shows_the_endpoint_without_its_credential(tmp_path,
                                                                               monkeypatch,
                                                                               capsys):
    config = _scope_config(tmp_path, monkeypatch,
                           '[prometheus]\nurl = "https://alice:secret@prom.example:9090"\n')
    assert preflight.run() == 0
    lines = capsys.readouterr().out.splitlines()
    assert "%-20s %s" % ("sgpu scope config", config) in lines
    assert "%-20s %s" % ("prometheus",
                         "https://***@prom.example:9090 (from [prometheus] url)") in lines
    assert not any("secret" in line for line in lines)
    surfaces = next(line for line in lines if line.startswith("surfaces"))
    assert surfaces.split(None, 1)[1].startswith("all ")
    assert surfaces.endswith(" present")


def test_preflight_names_each_file_without_a_credential(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", "https://alice:SENTINEL@prom.example.org")
    (tmp_path / "alice:SENTINEL@prom.example.org").mkdir()
    (tmp_path / "alice:SENTINEL@prom.example.org" / "view.toml").write_text("")
    monkeypatch.setenv("SGPU_VIEW_CONFIG",
                       "%s//alice:SENTINEL@prom.example.org/view.toml" % tmp_path)
    preflight.run()
    out = capsys.readouterr().out
    shown = "%s//***@prom.example.org/view.toml" % tmp_path
    assert "SENTINEL" not in out
    assert "%-20s %s" % ("sgpu view config", shown) in out.splitlines()
    assert "***@prom.example.org (absent; built-in defaults)" in out


def test_preflight_is_a_command_of_sgpu_view(tmp_path, monkeypatch, capsys):
    _scope_config(tmp_path, monkeypatch, '[prometheus]\nurl = "http://prom.example:9090"\n')
    assert preflight.main([]) == 0
    assert "http://prom.example:9090" in capsys.readouterr().out


def test_a_view_file_named_with_c_leaves_the_scope_file_in_force(tmp_path, monkeypatch,
                                                                 capsys):
    from sgpu import cli as root
    scope_file = _scope_config(tmp_path, monkeypatch,
                               '[prometheus]\nurl = "http://prom.example:9090"\n')
    view_file = tmp_path / "view.toml"
    view_file.write_text('[view]\nwindow = "2h"\n')
    assert root.main(["view", "preflight", "-c", str(view_file)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "%-20s %s" % ("sgpu view config", view_file) in lines
    assert "%-20s %s" % ("sgpu scope config", scope_file) in lines
    assert "%-20s %s" % ("prometheus", "http://prom.example:9090 (from [prometheus] url)") in lines


def test_a_view_file_named_with_c_must_exist(tmp_path, capsys):
    from sgpu import cli as root
    absent = tmp_path / "absent.toml"
    assert root.main(["view", "preflight", "-c", str(absent)]) == 2
    assert "config file not found: %s" % absent in capsys.readouterr().err


def test_an_endpoint_that_cannot_be_found_is_flagged_before_a_fetch_fails(tmp_path,
                                                                        monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    rows = _rows()
    assert rows["sgpu scope config"].endswith("(absent; built-in defaults)")
    assert rows["prometheus"].startswith("UNRESOLVED; a live fetch will fail (")
    assert rows["[metrics] timeseries"].endswith(" specs")


def test_a_named_config_that_does_not_exist_is_reported_unresolved(tmp_path, monkeypatch):
    absent = str(tmp_path / "absent.toml")
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", absent)
    rows = preflight.describe()
    assert ("sgpu scope config", "%s (absent; built-in defaults)" % absent) in rows
    assert any(label == "sgpu scope config" and value.startswith("UNRESOLVED (ScopeError: ")
               for label, value in rows), rows
    assert not any(label == "prometheus" for label, _value in rows)


def test_a_config_that_does_not_parse_is_reported_unresolved(tmp_path, monkeypatch):
    broken = _scope_config(tmp_path, monkeypatch, "[prometheus\nurl = \n")
    rows = preflight.describe()
    assert ("sgpu scope config", broken) in rows
    assert any(value.startswith("UNRESOLVED (") for label, value in rows
               if label == "sgpu scope config"), rows


def test_a_scope_that_cannot_be_imported_is_all_that_is_reported(monkeypatch):
    import sgpu
    monkeypatch.delattr(sgpu, "scope")
    monkeypatch.setitem(sys.modules, "sgpu.scope", None)
    rows = preflight.describe()
    assert len(rows) == 1
    assert rows[0][0] == "sgpu scope"
    assert rows[0][1].startswith("NOT IMPORTABLE (")


def test_a_layer_missing_a_function_is_named_and_fails_preflight(monkeypatch, capsys):
    monkeypatch.setattr("sgpu.scope.config._discover_site_jobstats_dir", lambda: None)
    monkeypatch.delattr("sgpu.scope.select.emit_timeseries")
    problems = preflight.missing_surfaces()
    assert "sgpu.scope.select has no emit_timeseries" in problems
    assert any(p.startswith("cannot inspect sgpu.scope.select.emit_timeseries") for p in problems)
    assert preflight.run() == 1
    err = capsys.readouterr().err
    assert "sgpu view cannot run against this measurement layer:" in err
    assert "  - sgpu.scope.select has no emit_timeseries" in err


def test_a_function_that_lost_a_keyword_is_named(monkeypatch):
    monkeypatch.setattr("sgpu.scope.report.classify_units",
                        lambda rows, columns, options: None)
    assert preflight.missing_surfaces() == [
        "sgpu.scope.report.classify_units does not take level=",
        "sgpu.scope.report.classify_units does not take failed="]


def test_a_module_that_cannot_be_imported_is_named(monkeypatch):
    monkeypatch.setitem(sys.modules, "sgpu.scope.plot", None)
    problems = preflight.missing_surfaces()
    assert [p for p in problems if p.startswith("cannot import sgpu.scope.plot (")], problems


def test_render_options_without_a_field_view_relies_on_are_named(monkeypatch):
    @dataclasses.dataclass
    class RenderOptions:
        combined: bool = False
        csv: bool = False
        header: bool = False
        cgroup_specs: tuple = ()

    monkeypatch.setattr("sgpu.scope.report.RenderOptions", RenderOptions)
    assert preflight.missing_surfaces() == [
        "sgpu.scope.report.RenderOptions has no window field"]


def test_render_options_that_are_not_a_dataclass_are_reported(monkeypatch):
    monkeypatch.setattr("sgpu.scope.report.RenderOptions", type("RenderOptions", (), {}))
    problems = preflight.missing_surfaces()
    assert [p for p in problems if p.startswith("cannot read RenderOptions fields (")], problems


def test_a_config_without_a_metric_list_view_reads_is_named(monkeypatch):
    metrics = types.SimpleNamespace(timeseries=(), extended=(), host_timeseries=())
    monkeypatch.setattr("sgpu.scope.config.load_config",
                        lambda *a, **k: types.SimpleNamespace(metrics=metrics))
    assert preflight.missing_surfaces() == ["sgpu scope config has no metrics.host_extended"]


def test_a_config_that_cannot_be_loaded_is_named(tmp_path, monkeypatch):
    _scope_config(tmp_path, monkeypatch, "[prometheus\n")
    problems = preflight.missing_surfaces()
    assert [p for p in problems if p.startswith("cannot load sgpu scope config (")], problems


def test_a_credential_in_an_endpoint_url_is_masked_and_anything_else_is_kept():
    assert preflight.scrub("https://alice:secret@prom.example:9090") == (
        "https://***@prom.example:9090")
    assert preflight.scrub("http://prom.example:9090/api") == "http://prom.example:9090/api"
    assert preflight.scrub("prom.example:9090") == "prom.example:9090"
    assert preflight.scrub("alice:secret@prom.example:9090") == "***@prom.example:9090"
    assert preflight.scrub("owner alice@example.org") == "owner alice@example.org"
