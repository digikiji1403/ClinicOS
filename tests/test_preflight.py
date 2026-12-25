from scripts.preflight import inspect_environment


def test_preflight_returns_environment_report():
    report = inspect_environment()
    assert "python" in report
    assert "platform" in report
    assert "packages" in report
    assert "torch" in report["packages"]
    assert "cuda_available" in report
    assert "readiness" in report
    assert "next_step" in report
