"""Subject management integration tests use a temporary database and the shipped WAV."""
import csv
import io
import json
from pathlib import Path
import subprocess
import wave

import joblib
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.audio_source import BrowserMicSource, FileSource, WavBytesSource
from src.data.subject_store import SubjectStore
from src.features.audio import FEATURE_NAMES

SAMPLE = Path("data/sample_audio.wav")
METRICS = json.loads(Path("artifacts/metrics.json").read_text())
THRESHOLD = METRICS["track_b_screening"]["mean_nested_threshold"]


@pytest.fixture
def store(tmp_path):
    return SubjectStore(tmp_path / "subjects.db")


@pytest.fixture(scope="module")
def model():
    return joblib.load("artifacts/screening_model.joblib")


def add(store, code):
    return store.add_subject(code, None, "Unspecified", "", True)


def test_subject_consent_and_unique_codes(store):
    with pytest.raises(ValueError, match="Consent"):
        store.add_subject("NV-01", 60, "Female", "", False)
    assert store.list_subjects() == []
    key = store.add_subject("NV-01", 60, "Female", "visit", True)
    with pytest.raises(ValueError, match="already"):
        add(store, "nv-01")
    saved, = store.list_subjects()
    assert saved["subject_id"] == key and saved["consent_given"] == 1
    assert saved["age"] == 60 and saved["notes"] == "visit"
    assert list(csv.DictReader(io.StringIO(store.export_csv(key))))[0]["recording_id"] == ""


def test_recording_isolation_export_and_deletion(store, model):
    first, second = add(store, "NV-01"), add(store, "NV-02")
    for subject, source in [(first, FileSource(SAMPLE)), (second, BrowserMicSource(SAMPLE.read_bytes()))]:
        result = store.screen_and_save(subject, source, model, THRESHOLD, "test-model")
        row, = store.recordings(subject)
        assert row["subject_id"] == subject and row["quality_flag"] == result["quality"].status.value
        assert row["model_version"] == "test-model"
        assert row["screening_probability"] == result["pd_probability"]
        assert row["screening_label"] == ("elevated" if result["pd_probability"] >= THRESHOLD else "not elevated")
        features = json.loads(row["features_json"])
        assert set(features) == set(FEATURE_NAMES) | {"PPE"}
        assert np.isfinite(features["PPE"])
        np.testing.assert_allclose([features[f] for f in FEATURE_NAMES], result["features"])
        assert (store.path.parent / row["wav_path"]).is_file()
    assert store.recordings(first)[0]["screening_probability"] == store.recordings(second)[0]["screening_probability"]
    exported, = csv.DictReader(io.StringIO(store.export_csv(first)))
    assert exported["subject_id"] == first and exported["PPE"] != ""
    assert exported["pseudonym_code"] == "NV-01"
    store.delete_subject(first)
    assert [s["subject_id"] for s in store.list_subjects()] == [second]
    assert store.recordings(first) == []
    assert not (store.path.parent / "recordings" / first).exists()
    assert (store.path.parent / store.recordings(second)[0]["wav_path"]).is_file()


def test_reject_has_no_screening_or_storage(store):
    key = add(store, "NV-03")
    buf = io.BytesIO()
    with wave.open(str(SAMPLE), "rb") as src, wave.open(buf, "wb") as cut:
        cut.setparams(src.getparams())
        cut.writeframes(src.readframes(src.getframerate() // 4))
    # A sentinel model with no predict_proba also catches inference before rejection.
    result = store.screen_and_save(key, WavBytesSource(buf.getvalue()), object(), THRESHOLD, "test")
    assert result["status"] == "REJECTED"
    assert result["features"] is result["pd_probability"] is result["prediction"] is None
    assert store.recordings(key) == []
    assert not (store.path.parent / "recordings").exists()


def test_subject_gitignore():
    for path in ["data/subjects.db", "data/subjects.db-wal", "data/recordings/id/voice.wav"]:
        subprocess.run(["git", "check-ignore", "-q", path], check=True)


def test_subject_form_record_and_confirm_delete(store):
    at = AppTest.from_string("""
import streamlit as st
import json
import joblib
from pathlib import Path
from app.components.tab_screening import render_screening_tab
from src.data.subject_store import SubjectStore
render_screening_tab(joblib.load('artifacts/screening_model.joblib'),
                     json.loads(Path('artifacts/metrics.json').read_text()),
                     SubjectStore(st.session_state['db']), 'ui-test')
""", default_timeout=30)
    at.session_state["db"] = store.path
    at.run()
    at.text_input[0].set_value("NV-DEMO")
    at.button[0].click().run()
    assert any("Consent" in el.value for el in at.error)
    at.text_input[0].set_value("NV-DEMO")
    at.checkbox[0].check()
    at.button[0].click().run()
    subject_id = store.list_subjects()[0]["subject_id"]
    at.radio[0].set_value("Sample WAV").run()
    next(b for b in at.button if "Screen and save" in b.label).click().run()
    assert not at.exception
    assert any("Screening indicator:" in el.value for el in at.success)
    at.selectbox(key=f"trend_{subject_id}").select("PPE estimate (bits)").run()
    assert at.dataframe[-1].value["PPE estimate (bits)"].tolist() == [0.0]
    assert at.button(key=f"delete_{subject_id}").disabled
    at.checkbox(key=f"confirm_delete_{subject_id}").check().run()
    at.button(key=f"delete_{subject_id}").click().run()
    assert not at.exception and store.list_subjects() == []


def test_interrupted_delete_recovers_on_reopen(store, model):
    subject = add(store, "NV-04")
    store.screen_and_save(subject, FileSource(SAMPLE), model, THRESHOLD, "test")
    folder = store.path.parent / "recordings" / subject
    staged = folder.with_name(".deleting-" + subject)
    folder.rename(staged)  # interruption before SQL commit
    reopened = SubjectStore(store.path)
    row, = reopened.recordings(subject)
    assert (store.path.parent / row["wav_path"]).is_file()
    folder.rename(staged)
    with reopened.connection() as conn:
        conn.execute("DELETE FROM subjects WHERE subject_id = ?", (subject,))
    SubjectStore(store.path)  # interruption after SQL commit
    assert not staged.exists()


def test_app_notice_reads_metrics_and_subjects_tab(store, monkeypatch):
    monkeypatch.setattr("src.data.subject_store.SubjectStore", lambda: store)
    at = AppTest.from_file(Path("app/streamlit_app.py").resolve(), default_timeout=60).run()
    assert not at.exception
    screening = METRICS["track_b_screening"]
    benchmark = f"(AUROC ~{screening['metrics_at_nested_threshold']['auroc']:.2f}, {screening['n_subjects']} subjects)"
    assert any("Research prototype, not a medical device or diagnosis." in item.value and benchmark in item.value
               for item in at.warning)
    assert at.tabs[0].label == "Subjects & voice screening"
