import ice.postconditions as postconditions


def test_path_postcondition_requires_the_expected_file(tmp_path):
    target = tmp_path / "result.txt"
    target.write_text("PASS", encoding="utf-8")

    result = postconditions.check_postconditions({"expect_path_exists": str(target)})

    assert result.applicable
    assert result.success


def test_absent_path_postcondition_fails_when_file_remains(tmp_path):
    target = tmp_path / "old.txt"
    target.write_text("still here", encoding="utf-8")

    result = postconditions.check_postconditions({"expect_path_absent": str(target)})

    assert result.applicable
    assert not result.success


def test_window_postcondition_uses_active_window_context(monkeypatch):
    class _Window:
        title = "Calculator"
        app_name = "Calculator"

    monkeypatch.setattr(postconditions, "get_active_window", lambda: _Window())

    assert postconditions.check_postconditions({"expect_window": "calculator"}).success
