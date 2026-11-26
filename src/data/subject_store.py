"""Local, consented subject profiles and their accepted screening recordings."""
from contextlib import closing, contextmanager
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import shutil
import sqlite3
from uuid import uuid4

from src.audio_source import AudioSource
from src.features.audio import FEATURE_NAMES
from src.features.pitch_entropy import pitch_period_entropy
from src.pipeline import screen_sound

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data/subjects.db"
SEX_OPTIONS = ("Unspecified", "Female", "Male", "Other")

SCHEMA = """
CREATE TABLE IF NOT EXISTS subjects (
    subject_id TEXT PRIMARY KEY NOT NULL,
    pseudonym_code TEXT COLLATE NOCASE NOT NULL UNIQUE,
    age INTEGER CHECK(age BETWEEN 0 AND 120),
    sex TEXT NOT NULL,
    notes TEXT NOT NULL,
    consent_given BOOLEAN NOT NULL CHECK(consent_given = 1),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS recordings (
    id INTEGER PRIMARY KEY,
    subject_id TEXT NOT NULL REFERENCES subjects(subject_id) ON DELETE CASCADE,
    recorded_at TEXT NOT NULL,
    wav_path TEXT NOT NULL UNIQUE,
    quality_flag TEXT NOT NULL CHECK(quality_flag IN ('PASS','WARN')),
    features_json TEXT NOT NULL,
    screening_probability REAL NOT NULL CHECK(screening_probability BETWEEN 0 AND 1),
    screening_label TEXT NOT NULL CHECK(screening_label IN ('elevated','not elevated')),
    model_version TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS recordings_by_subject ON recordings(subject_id, recorded_at, id);
"""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class SubjectStore:
    def __init__(self, db_path=DEFAULT_DB):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.executescript(SCHEMA)
        self._recover_deletions()

    def _recover_deletions(self):
        """Finish a committed removal, or restore WAVs after an interrupted rollback."""
        root = self.path.parent / "recordings"
        if not any(root.glob(".deleting-*")):
            return
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for staged in root.glob(".deleting-*"):
                subject_id = staged.name.removeprefix(".deleting-")
                exists = conn.execute("SELECT 1 FROM subjects WHERE subject_id = ?", (subject_id,)).fetchone()
                if exists:
                    staged.rename(root / subject_id)
                else:
                    shutil.rmtree(staged)

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                yield conn

    def add_subject(self, code, age, sex, notes, consent_given):
        if consent_given is not True:
            raise ValueError("Consent is required to save a subject.")
        code = code.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", code):
            raise ValueError("Use a pseudonym code of 1–40 letters, digits, underscores or hyphens.")
        if age is not None and (type(age) is not int or not 0 <= age <= 120):
            raise ValueError("Enter age in whole years between 0 and 120.")
        if sex not in SEX_OPTIONS:
            raise ValueError("Choose a listed sex or Unspecified.")
        subject_id = uuid4().hex
        with self.connection() as conn:
            try:
                conn.execute(
                    "INSERT INTO subjects VALUES (?, ?, ?, ?, ?, 1, ?)",
                    (subject_id, code, age, sex, notes.strip(), utc_now()),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("That pseudonym code is already in use.") from exc
        return subject_id

    def list_subjects(self):
        with self.connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM subjects ORDER BY pseudonym_code")]

    def recordings(self, subject_id):
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM recordings WHERE subject_id = ? ORDER BY recorded_at, id", (subject_id,)
            )
            return [dict(row) for row in rows]

    @staticmethod
    def _check_subject(conn, subject_id):
        if not conn.execute(
            "SELECT 1 FROM subjects WHERE subject_id = ? AND consent_given = 1", (subject_id,)
        ).fetchone():
            raise ValueError("Select a subject with recorded consent.")

    def screen_and_save(self, subject_id, source: AudioSource, model, threshold, model_version):
        with self.connection() as conn:
            self._check_subject(conn, subject_id)
        sound = source.get_sound()  # Acquire once, including for future device sources.
        result = screen_sound(sound, model, threshold)
        if result["status"] == "REJECTED":
            return result
        features = dict(zip(FEATURE_NAMES, map(float, result["features"]), strict=True))
        features["PPE"] = pitch_period_entropy(sound)
        encoded = json.dumps(features, allow_nan=False)
        relative = Path("recordings") / subject_id / (uuid4().hex + ".wav")
        wav = self.path.parent / relative
        label = "elevated" if result["prediction"] else "not elevated"

        try:
            with self.connection() as conn:
                conn.execute("BEGIN IMMEDIATE")
                self._check_subject(conn, subject_id)  # Subject may have been deleted during inference.
                wav.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                sound.save(str(wav), "WAV")
                conn.execute(
                    """INSERT INTO recordings(subject_id, recorded_at, wav_path, quality_flag,
                       features_json, screening_probability, screening_label, model_version)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (subject_id, utc_now(), relative.as_posix(), result["quality"].status.value,
                     encoded, result["pd_probability"], label, model_version),
                )
        except BaseException:
            wav.unlink(missing_ok=True)
            raise
        result["screening_label"] = label
        return result

    def delete_subject(self, subject_id):
        original = self.path.parent / "recordings" / subject_id
        staged = original.with_name(".deleting-" + subject_id)
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._check_subject(conn, subject_id)
            if original.exists():
                original.rename(staged)
            try:
                conn.execute("DELETE FROM subjects WHERE subject_id = ?", (subject_id,))
                conn.commit()
            except BaseException:
                if staged.exists():
                    staged.rename(original)
                raise
        self._recover_deletions()

    def export_csv(self, subject_id):
        """One row per recording, or one demographics row for an empty profile."""
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT s.*, r.id AS recording_id, r.recorded_at, r.wav_path, r.quality_flag,
                          r.screening_probability, r.screening_label, r.model_version, r.features_json
                   FROM subjects s LEFT JOIN recordings r ON r.subject_id = s.subject_id
                   WHERE s.subject_id = ? ORDER BY r.recorded_at, r.id""", (subject_id,)
            )
            fields = [col[0] for col in rows.description if col[0] != "features_json"]
            output = io.StringIO(newline="")
            writer = csv.DictWriter(output, fieldnames=fields + FEATURE_NAMES + ["PPE"])
            writer.writeheader()
            for row in rows:
                item = dict(row)
                item.update(json.loads(item.pop("features_json") or "{}"))
                # Notes are free text and can be opened in a spreadsheet.
                if item["notes"].lstrip().startswith(("=", "+", "-", "@")):
                    item["notes"] = "'" + item["notes"]
                writer.writerow(item)
            return output.getvalue()
