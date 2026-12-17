import random
import sqlite3
import pickle
from pathlib import Path
from datetime import datetime

import numpy as np
from sklearn.metrics import silhouette_score
from flask import Flask, jsonify, render_template

from climate import climate_bp
from data_gen import generate_batch, random_batch_size

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "meteo.db"
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.register_blueprint(climate_bp, url_prefix="/api")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def add_new_batch(n=None):
    if n is None:
        n = random_batch_size()

    rows = generate_batch(n)

    conn = get_db()
    cur = conn.cursor()

    cur.executemany(
        "INSERT INTO history (Temperature, Humidity) VALUES (?, ?)",
        rows
    )

    conn.commit()
    conn.close()

    return rows


@app.route("/")
def index():
    return render_template("index.html")


# Получение журнала обучения
@app.route("/api/training_logs", methods=["GET"])
def training_logs():
    conn = get_db()

    logs = conn.execute(
        """
        SELECT timestamp, model_version, status, inertia, silhouette
        FROM training_logs
        ORDER BY id DESC
        LIMIT 20
        """
    ).fetchall()

    conn.close()

    return jsonify([dict(row) for row in logs])


# Дообучение существующей модели
@app.route("/api/train", methods=["POST"])
def train_model():
    conn = None
    version = 1

    try:
        # Запоминаем последнюю запись истории
        conn = get_db()

        last_id = conn.execute(
            "SELECT COALESCE(MAX(id), 0) FROM history"
        ).fetchone()[0]

        conn.close()
        conn = None

        # Генерируем новые данные
        add_new_batch()

        # Загружаем новые данные именно из SQLite
        conn = get_db()

        rows = conn.execute(
            """
            SELECT Temperature, Humidity
            FROM history
            WHERE id > ?
            """,
            (last_id,)
        ).fetchall()

        conn.close()
        conn = None

        X = np.array(
            [[row["Temperature"], row["Humidity"]] for row in rows],
            dtype=float
        )

        if len(X) < 5:
            raise ValueError("Недостаточно данных для обучения")

        # Загружаем исходную модель
        with open(MODEL_PATH, "rb") as f:
            payload = pickle.load(f)

        model = payload["model"]
        version = int(payload["version"]) + 1

        # Продолжаем обучение существующей модели
        model.partial_fit(X)

        # Рассчитываем метрики
        inertia = float(model.inertia_)

        labels = model.predict(X)
        unique_labels = np.unique(labels)

        silhouette = None

        if 2 <= len(unique_labels) < len(X):
            silhouette = float(silhouette_score(X, labels))

        # Сохраняем обновлённую модель и новую версию
        new_payload = {
            "model": model,
            "version": version
        }

        with open(MODEL_PATH, "wb") as f:
            pickle.dump(new_payload, f)

        # Записываем успешное обучение
        conn = get_db()

        conn.execute(
            """
            INSERT INTO training_logs
            (timestamp, model_version, status, inertia, silhouette)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                str(version),
                "success",
                inertia,
                silhouette
            )
        )

        conn.commit()
        conn.close()
        conn = None

        return jsonify({
            "message": "Дообучение успешно завершено!",
            "version": version,
            "inertia": inertia,
            "silhouette": silhouette
        })

    except Exception as e:
        if conn is not None:
            conn.close()

        # Записываем ошибку в журнал
        try:
            conn = get_db()

            conn.execute(
                """
                INSERT INTO training_logs
                (timestamp, model_version, status, inertia, silhouette)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    str(version),
                    "error: " + str(e)[:150],
                    None,
                    None
                )
            )

            conn.commit()
            conn.close()

        except Exception:
            pass

        return jsonify({
            "error": str(e),
            "message": "Ошибка при дообучении модели"
        }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
