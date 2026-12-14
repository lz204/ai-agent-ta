from app import config
from app.memory import store as store_mod


def _use_tmp_db(monkeypatch, tmp_path):
    new_settings = type(config.settings)(**{**config.settings.__dict__, "data_dir": tmp_path})
    monkeypatch.setattr(store_mod, "settings", new_settings)
    store_mod.reset_db()


def test_profile_and_sm2(tmp_path, monkeypatch):
    _use_tmp_db(monkeypatch, tmp_path)
    q = {"quiz_id": "q_test", "title": "t", "topic": "闭包"}
    store_mod.record_attempt("u1", q, passed=False, failed_cases=2, error="wrong", code="x", topic="闭包")
    p = store_mod.get_profile("u1")
    assert "闭包" in p["weak_topics"]
    r = store_mod.schedule_review("u1", "q_test", passed=False)
    assert r["interval_days"] == 1.0
    assert r["lapses"] == 1
    r2 = store_mod.schedule_review("u1", "q_test", passed=True)
    assert r2["repetitions"] == 1
    r3 = store_mod.schedule_review("u1", "q_test", passed=True)
    assert r3["repetitions"] == 2 and r3["interval_days"] == 3.0
    assert "q_test" not in store_mod.due_reviews("u1")
    assert "q_test" in store_mod.due_reviews("u1", now=r3["due_at"] + 1)
    store_mod.reset_db()


def test_question_roundtrip(tmp_path, monkeypatch):
    _use_tmp_db(monkeypatch, tmp_path)
    store_mod.save_question({"quiz_id": "q_001", "title": "t", "topic": "x", "difficulty": 1, "prompt": "p",
                             "test_cases": [{"input": "1", "expected": "1"}], "time_limit_ms": 1000,
                             "is_assignment": False, "source_chunk_ids": []})
    q = store_mod.get_question("q_001")
    assert q["test_cases"][0]["expected"] == "1"
    assert q["is_assignment"] is False
    store_mod.reset_db()
