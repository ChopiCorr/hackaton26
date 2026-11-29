"""Server-side imports and chart filtering used by the React workspace."""

from fastapi.testclient import TestClient

from backend.api.main import app


def test_bmw_upload_chart_and_midnight(tmp_path, monkeypatch):
    from backend.analytics import config
    from backend.api import logs

    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path)
    logs.load.cache_clear()
    with TestClient(app) as client:
        response = client.post(
            "/logs",
            json=[
                {
                    "trip": "A",
                    "timestamp": "2020-06-01T23:59:59",
                    "battery_voltage_v": 350,
                },
                {
                    "trip": "A",
                    "timestamp": "2020-06-02T00:00:01",
                    "battery_voltage_v": 349,
                },
            ],
        )
        assert response.status_code == 201
        meta = response.json()
        assert meta["days"] == ["2020-06-01", "2020-06-02"]
        assert "values" not in meta["signals"]["channels"][0]
        chart = client.get(
            f"/logs/{meta['logId']}/chart",
            params={
                "event_id": "A",
                "channel": 0,
                "day": "2020-06-02",
            },
        )
        assert chart.status_code == 200
        assert chart.json() == {"t": ["2020-06-02T00:00:01"], "values": [349]}
        assert (
            client.post("/logs", json=[{"battery_voltage_v": 340}]).status_code == 422
        )
    logs.load.cache_clear()


def test_chart_keeps_spikes_and_gaps(tmp_path, monkeypatch):
    from backend.analytics import config
    from backend.api import logs

    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path)
    rows = [{"trip": "A", "time_s": i, "battery_voltage_v": 350} for i in range(2000)]
    rows[100]["battery_voltage_v"] = 400
    rows[101]["battery_voltage_v"] = None
    data = logs.read_bmw(rows)
    logs.save("a" * 64, data)
    chart = logs.chart("a" * 64, "A", 0, "")
    assert len(chart["t"]) < 2000
    assert 400 in chart["values"] and None in chart["values"]
    assert chart["t"][0] == 0 and chart["t"][-1] == 1999
    logs.load.cache_clear()
