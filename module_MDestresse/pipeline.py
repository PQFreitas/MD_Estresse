"""Orquestrador ponta a ponta do fluxo CRISP-DM sobre a base CLAS."""

from __future__ import annotations

import time

from loguru import logger
import typer

from module_MDestresse.config import (
    BLOCKS_METADATA_PATH,
    CLAS_ROOT_DIR,
    DATA_AUDIT_JSON_PATH,
    DATA_AUDIT_SUMMARY_PATH,
    EXCLUSION_LOG_PATH,
    FEATURES_CSV_PATH,
    FEATURES_PARQUET_PATH,
    FIGURES_DIR,
    INTERIM_BLOCKS_DIR,
    INTERIM_DATA_DIR,
    MAX_VALID_QUALITY,
    WINDOW_OVERLAP,
    WINDOW_SEC,
)
from module_MDestresse.dataset import main as run_dataset
from module_MDestresse.features import main as run_features
from module_MDestresse.modeling.train import main as run_train
from module_MDestresse.plots import main as run_plots

app = typer.Typer(
    help="Executa todo o pipeline CRISP-DM: auditoria -> preparo -> atributos -> treino -> figuras."
)


@app.command()
def main(
    cv_strategy: str = typer.Option("loso", help="Validacao externa: 'loso' ou 'groupkfold'."),
    run_pca_ablation: bool = typer.Option(True, help="Inclui comparacao alternativa com PCA."),
    fast_grid: bool = typer.Option(False, help="Usa grade reduzida de hiperparametros."),
    n_jobs: int = typer.Option(-1, help="Processos paralelos na validacao cruzada."),
) -> None:
    """Executa todas as etapas do experimento em sequencia reproduzivel."""
    t0 = time.perf_counter()

    logger.info("=== [1/4] Auditoria e Pre-processamento dos Sinais (dataset.py) ===")
    run_dataset(
        clas_root=CLAS_ROOT_DIR,
        output_blocks_dir=INTERIM_BLOCKS_DIR,
        metadata_out=BLOCKS_METADATA_PATH,
        audit_json_out=DATA_AUDIT_JSON_PATH,
        audit_csv_out=DATA_AUDIT_SUMMARY_PATH,
        max_quality=MAX_VALID_QUALITY,
    )

    logger.info(
        "=== [2/4] Segmentacao em Janelas de 30 s e Extracao de Atributos (features.py) ==="
    )
    run_features(
        metadata_path=BLOCKS_METADATA_PATH,
        interim_dir=INTERIM_DATA_DIR,
        features_parquet_out=FEATURES_PARQUET_PATH,
        features_csv_out=FEATURES_CSV_PATH,
        exclusion_log_out=EXCLUSION_LOG_PATH,
        window_sec=WINDOW_SEC,
        overlap=WINDOW_OVERLAP,
    )

    logger.info("=== [3/4] Modelagem, Validacao Inter-Sujeitos e Wilcoxon (modeling/train.py) ===")
    run_train(
        features_path=FEATURES_PARQUET_PATH,
        cv_strategy=cv_strategy,
        run_pca_ablation=run_pca_ablation,
        fast_grid=fast_grid,
        n_jobs=n_jobs,
    )

    logger.info("=== [4/4] Geracao de Figuras Academicas (plots.py) ===")
    run_plots(figures_dir=FIGURES_DIR)

    elapsed = time.perf_counter() - t0
    logger.success(f"Pipeline CRISP-DM completo finalizado em {elapsed:.1f} s.")


if __name__ == "__main__":
    app()
