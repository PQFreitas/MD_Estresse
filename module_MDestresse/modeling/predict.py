"""Inferencia de estados de carga cognitiva a partir do melhor modelo treinado."""

from __future__ import annotations

from pathlib import Path

import joblib
from loguru import logger
import pandas as pd
import typer

from module_MDestresse.config import (
    BEST_MODEL_PATH,
    CLASS_LABELS,
    FEATURES_PARQUET_PATH,
    PROCESSED_DATA_DIR,
)

app = typer.Typer(help="Executa inferencia com o melhor modelo salvo em models/best_model.joblib.")


def predict_from_artifact(
    features_df: pd.DataFrame, model_path: Path = BEST_MODEL_PATH
) -> pd.DataFrame:
    """Carrega artefato salvo e gera classes preditas e probabilidades de alta carga."""
    artifact = joblib.load(model_path)
    feature_names: list[str] = artifact["feature_names"]
    pipeline = artifact["pipeline"]

    missing_cols = [c for c in feature_names if c not in features_df.columns]
    if missing_cols:
        raise ValueError(f"Colunas de atributos ausentes para inferencia: {missing_cols}")

    X = features_df[feature_names].to_numpy(dtype=float)
    preds = pipeline.predict(X)
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X)[:, 1]
    else:
        import numpy as np

        scores = pipeline.decision_function(X)
        probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -30.0, 30.0)))

    meta_cols = [
        c
        for c in ("participant_id", "setup", "block_id", "block_type", "window_idx", "label")
        if c in features_df.columns
    ]
    out_df = features_df[meta_cols].copy() if meta_cols else pd.DataFrame(index=features_df.index)
    out_df["predicted_label"] = preds.astype(int)
    out_df["predicted_class"] = [CLASS_LABELS[int(p)] for p in preds]
    out_df["prob_high_cognitive_load"] = probs
    return out_df


@app.command()
def main(
    features_path: Path = typer.Option(
        FEATURES_PARQUET_PATH, help="Tabela de atributos (.parquet ou .csv)."
    ),
    model_path: Path = typer.Option(BEST_MODEL_PATH, help="Caminho do modelo salvo (.joblib)."),
    predictions_path: Path = typer.Option(
        PROCESSED_DATA_DIR / "predictions.csv", help="Caminho de saida das predicoes em CSV."
    ),
) -> None:
    """Aplica o modelo salvo sobre uma tabela de atributos e salva as predicoes."""
    df = (
        pd.read_parquet(features_path)
        if features_path.suffix == ".parquet"
        else pd.read_csv(features_path)
    )
    out_df = predict_from_artifact(df, model_path=model_path)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(predictions_path, index=False)
    logger.success(f"Inferencia concluida: {len(out_df)} predicoes salvas em {predictions_path}.")


if __name__ == "__main__":
    app()
