import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
MODELS_PATH = ROOT / "models"
ACTIVE_MODEL_PATH = MODELS_PATH / "active_model.json"


def get_active_version():
    if not ACTIVE_MODEL_PATH.exists():
        return "v1"

    with open(ACTIVE_MODEL_PATH, encoding="utf-8") as file:
        return json.load(file)["version"]


def load_active_model():
    version = get_active_version()
    model_path = MODELS_PATH / f"model_{version}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Модель {version} не найдена.")

    return joblib.load(model_path)


def activate_model(version):
    model_path = MODELS_PATH / f"model_{version}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Модель {version} не найдена.")

    if version != "v1":
        metadata_path = MODELS_PATH / f"model_{version}.json"

        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)

        if not metadata.get("approved_for_production", False):
            raise ValueError("Модель не прошла проверку качества.")

    with open(ACTIVE_MODEL_PATH, "w", encoding="utf-8") as file:
        json.dump({"version": version}, file, indent=4)

    print(f"Активирована модель {version}.")


def rollback_model():
    activate_model("v1")
