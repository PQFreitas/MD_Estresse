"""Modelagem, validacao cruzada inter-sujeitos (LOSO/GroupKFold) e testes estatisticos.

Implementa as fases de Modelagem (CRISP-DM Fase 4) e Avaliacao (CRISP-DM Fase 5):
- Comparacao sob as mesmas condicoes de: Baseline (Classe Majoritaria), Regressao Logistica,
  SVM (RBF), Random Forest e XGBoost.
- Pipeline sem vazamento de dados (imputacao, padronizacao, remocao de baixa variancia,
  filtro de correlacao e selecao por importancia do Random Forest, alem de ablacao com PCA),
  sempre ajustado exclusivamente sobre os participantes de treino de cada particao.
- Busca em grade aninhada com GroupKFold interno (por participante).
- Metricas por participante e agregadas: Acuracia Balanceada (principal), Precisao,
  Revocacao, F1-score, ROC-AUC e Matriz de Confusao.
- Teste de Wilcoxon pareado com correcao de Holm-Bonferroni entre todos os pares de modelos.
"""

from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
from typing import Any

import joblib
from loguru import logger
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import typer

from module_MDestresse.config import (
    BEST_MODEL_PATH,
    CONFUSION_MATRICES_PATH,
    CORRELATION_THRESHOLD,
    DATA_AUDIT_JSON_PATH,
    EXCLUSION_LOG_PATH,
    EXPERIMENT_SUMMARY_MD_PATH,
    FEATURE_IMPORTANCES_PATH,
    FEATURES_PARQUET_PATH,
    GROUP_KFOLD_SPLITS,
    INNER_CV_SPLITS,
    MODEL_RESULTS_SUMMARY_PATH,
    MODELS_DIR,
    OOF_PREDICTIONS_PATH,
    PCA_ABLATION_SUMMARY_PATH,
    PCA_VARIANCE_RATIO,
    PER_SUBJECT_METRICS_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    VARIANCE_THRESHOLD,
    WILCOXON_TESTS_PATH,
)
from module_MDestresse.modeling.transformers import (
    BalancedXGBClassifier,
    CorrelationFilter,
    RFImportanceSelector,
)

app = typer.Typer(help="Treinamento, validacao LOSO/GroupKFold e comparacao estatistica.")

METADATA_COLS = frozenset(
    {
        "participant_id",
        "setup",
        "block_id",
        "block_type",
        "window_idx",
        "window_start_sec",
        "window_duration_sec",
        "label",
    }
)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Retorna a lista ordenada de colunas de atributos fisiologicos."""
    return [c for c in df.columns if c not in METADATA_COLS]


def build_preprocessing_pipeline(mode: str = "selection") -> Pipeline:
    """Constroi o pipeline de preparacao de atributos ajustado apenas no treino.

    Args:
        mode: 'selection' (imputacao -> scaler -> variancia -> correlacao -> RFImportance)
              ou 'pca' (imputacao -> scaler -> variancia -> correlacao -> PCA 95%).
    """
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("var_thresh", VarianceThreshold(threshold=VARIANCE_THRESHOLD)),
        ("corr_filter", CorrelationFilter(threshold=CORRELATION_THRESHOLD)),
    ]
    if mode == "selection":
        steps.append(
            (
                "selector",
                RFImportanceSelector(
                    n_estimators=100,
                    min_features=8,
                    threshold="median",
                    random_state=RANDOM_STATE,
                ),
            )
        )
    elif mode == "pca":
        steps.append(("pca", PCA(n_components=PCA_VARIANCE_RATIO, random_state=RANDOM_STATE)))
    else:
        raise ValueError(f"Modo de preparacao desconhecido: {mode}")
    return Pipeline(steps)


def get_model_specs(fast_grid: bool = False) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Define os cinco modelos do estudo e suas grades de hiperparametros."""
    if fast_grid:
        return {
            "Baseline": (DummyClassifier(strategy="most_frequent"), {}),
            "Regressao Logistica": (
                LogisticRegression(
                    class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
                ),
                {"C": [0.1, 1.0]},
            ),
            "SVM (RBF)": (
                SVC(
                    kernel="rbf",
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
                {"C": [1.0], "gamma": ["scale"]},
            ),
            "Random Forest": (
                RandomForestClassifier(
                    class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1
                ),
                {"n_estimators": [100], "max_depth": [5, None]},
            ),
            "XGBoost": (
                BalancedXGBClassifier(random_state=RANDOM_STATE, n_jobs=1),
                {"n_estimators": [100], "max_depth": [3], "learning_rate": [0.1]},
            ),
        }

    return {
        "Baseline": (DummyClassifier(strategy="most_frequent"), {}),
        "Regressao Logistica": (
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
            {"C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "SVM (RBF)": (
            SVC(
                kernel="rbf",
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.01, 0.1]},
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1),
            {"n_estimators": [100, 300], "max_depth": [5, 10, None], "min_samples_leaf": [1, 5]},
        ),
        "XGBoost": (
            BalancedXGBClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "n_estimators": [100, 200],
                "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1],
                "subsample": [0.8, 1.0],
            },
        ),
    }


def _safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def _compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict[str, float]:
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": _safe_roc_auc(y_true, y_prob),
    }


def _get_selected_feature_names(prep_pipe: Pipeline, feature_names: list[str]) -> list[str]:
    """Rastreia os nomes originais dos atributos que sobreviveram ao pipeline de selecao."""
    names = np.asarray(feature_names)
    for step_name in ("var_thresh", "corr_filter", "selector"):
        if step_name in prep_pipe.named_steps:
            step = prep_pipe.named_steps[step_name]
            names = names[step.get_support()]
    return names.tolist()


def _tune_models_on_train_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    model_specs: dict[str, tuple[Any, dict[str, list[Any]]]],
    prep_mode: str,
    inner_splits: int = INNER_CV_SPLITS,
) -> dict[str, dict[str, Any]]:
    """Executa busca em grade interna agrupada por participante sem vazamento de dados."""
    n_unique_groups = len(np.unique(groups_train))
    n_splits = min(inner_splits, n_unique_groups)
    inner_cv = GroupKFold(n_splits=n_splits)

    # Pre-ajusta o pipeline de preparacao uma vez por fold interno (mesmas condicoes para todos)
    inner_transformed: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for in_tr, in_val in inner_cv.split(X_train, y_train, groups_train):
        prep = build_preprocessing_pipeline(mode=prep_mode)
        X_in_tr = prep.fit_transform(X_train[in_tr], y_train[in_tr])
        X_in_val = prep.transform(X_train[in_val])
        inner_transformed.append((X_in_tr, y_train[in_tr], X_in_val, y_train[in_val]))

    best_params_per_model: dict[str, dict[str, Any]] = {}
    for model_name, (estimator, param_grid) in model_specs.items():
        if not param_grid:
            best_params_per_model[model_name] = {}
            continue

        best_score = -np.inf
        best_params: dict[str, Any] = {}
        for params in ParameterGrid(param_grid):
            scores = []
            for X_in_tr, y_in_tr, X_in_val, y_in_val in inner_transformed:
                clf = clone(estimator).set_params(**params)
                clf.fit(X_in_tr, y_in_tr)
                preds = clf.predict(X_in_val)
                scores.append(balanced_accuracy_score(y_in_val, preds))
            mean_score = float(np.mean(scores))
            if mean_score > best_score:
                best_score = mean_score
                best_params = dict(params)
        best_params_per_model[model_name] = best_params

    return best_params_per_model


def _run_single_outer_fold(
    fold_idx: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_names: list[str],
    model_specs: dict[str, tuple[Any, dict[str, list[Any]]]],
    prep_mode: str,
    inner_splits: int,
) -> dict[str, Any]:
    """Executa um fold externo (um participante no LOSO ou um grupo no GroupKFold)."""
    X_train, y_train, groups_train = X[train_idx], y[train_idx], groups[train_idx]
    X_test = X[test_idx]

    # Garantia explicita contra vazamento de participantes
    assert len(set(groups[train_idx]).intersection(set(groups[test_idx]))) == 0

    best_params_map = _tune_models_on_train_fold(
        X_train, y_train, groups_train, model_specs, prep_mode=prep_mode, inner_splits=inner_splits
    )

    # Ajusta pipeline de preparacao exclusivamente no treino externo
    prep = build_preprocessing_pipeline(mode=prep_mode)
    X_train_proc = prep.fit_transform(X_train, y_train)
    X_test_proc = prep.transform(X_test)

    fold_preds: dict[str, np.ndarray] = {}
    fold_probs: dict[str, np.ndarray] = {}
    rf_importances = np.zeros(len(feature_names), dtype=np.float64)
    xgb_importances = np.zeros(len(feature_names), dtype=np.float64)

    selected_names = (
        _get_selected_feature_names(prep, feature_names) if prep_mode == "selection" else []
    )
    name_to_idx = {name: i for i, name in enumerate(feature_names)}

    for model_name, (estimator, _) in model_specs.items():
        if model_name == "Baseline":
            clf = clone(estimator)
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            probs = clf.predict_proba(X_test)[:, 1]
        else:
            clf = clone(estimator).set_params(**best_params_map[model_name])
            clf.fit(X_train_proc, y_train)
            preds = clf.predict(X_test_proc)
            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X_test_proc)[:, 1]
            else:
                # Escore continuo via funcao de decisao (ex.: SVM sem calibracao interna)
                scores = clf.decision_function(X_test_proc)
                probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -30.0, 30.0)))

            if prep_mode == "selection" and model_name == "Random Forest":
                for feat_name, imp in zip(selected_names, clf.feature_importances_):
                    rf_importances[name_to_idx[feat_name]] = float(imp)
            elif prep_mode == "selection" and model_name == "XGBoost":
                for feat_name, imp in zip(selected_names, clf.feature_importances_):
                    xgb_importances[name_to_idx[feat_name]] = float(imp)

        fold_preds[model_name] = preds.astype(np.int32)
        fold_probs[model_name] = probs.astype(np.float64)

    return {
        "fold_idx": fold_idx,
        "test_idx": test_idx,
        "preds": fold_preds,
        "probs": fold_probs,
        "best_params": best_params_map,
        "n_features_after_prep": int(X_train_proc.shape[1]),
        "rf_importances": rf_importances,
        "xgb_importances": xgb_importances,
    }


def run_subject_independent_cv(
    df: pd.DataFrame,
    cv_strategy: str = "loso",
    prep_mode: str = "selection",
    fast_grid: bool = False,
    n_jobs: int = -1,
    inner_splits: int = INNER_CV_SPLITS,
) -> dict[str, Any]:
    """Executa validacao cruzada inter-sujeitos aninhada (LOSO ou GroupKFold)."""
    feature_names = get_feature_columns(df)
    X = df[feature_names].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=np.int32)
    groups = df["participant_id"].to_numpy(dtype=np.int32)
    model_specs = get_model_specs(fast_grid=fast_grid)

    if cv_strategy == "loso":
        outer_cv = LeaveOneGroupOut()
        splits = list(outer_cv.split(X, y, groups))
    elif cv_strategy == "groupkfold":
        n_splits = min(GROUP_KFOLD_SPLITS, len(np.unique(groups)))
        outer_cv = GroupKFold(n_splits=n_splits)
        splits = list(outer_cv.split(X, y, groups))
    else:
        raise ValueError(f"Estrategia CV invalida: {cv_strategy}. Use 'loso' ou 'groupkfold'.")

    logger.info(
        f"Executando validacao {cv_strategy.upper()} ({len(splits)} folds, modo='{prep_mode}') "
        f"em {len(df)} janelas de {len(np.unique(groups))} participantes..."
    )

    fold_results = joblib.Parallel(n_jobs=n_jobs, prefer="processes")(
        joblib.delayed(_run_single_outer_fold)(
            fold_idx=i,
            train_idx=tr_idx,
            test_idx=te_idx,
            X=X,
            y=y,
            groups=groups,
            feature_names=feature_names,
            model_specs=model_specs,
            prep_mode=prep_mode,
            inner_splits=inner_splits,
        )
        for i, (tr_idx, te_idx) in enumerate(splits)
    )

    # Reconstroi vetores out-of-fold completos
    n_samples = len(df)
    oof_preds = {m: np.empty(n_samples, dtype=np.int32) for m in model_specs}
    oof_probs = {m: np.empty(n_samples, dtype=np.float64) for m in model_specs}
    rf_imp_folds = []
    xgb_imp_folds = []
    n_feats_folds = []

    for res in fold_results:
        te_idx = res["test_idx"]
        n_feats_folds.append(res["n_features_after_prep"])
        rf_imp_folds.append(res["rf_importances"])
        xgb_imp_folds.append(res["xgb_importances"])
        for m in model_specs:
            oof_preds[m][te_idx] = res["preds"][m]
            oof_probs[m][te_idx] = res["probs"][m]

    # Metricas por participante (base para media +/- DP e teste de Wilcoxon pareado)
    per_subject_rows: list[dict[str, Any]] = []
    unique_parts = sorted(df["participant_id"].unique().tolist())
    setup_map = df.groupby("participant_id")["setup"].first().to_dict()

    for pid in unique_parts:
        mask = groups == pid
        y_sub = y[mask]
        for m in model_specs:
            met = _compute_metrics(y_sub, oof_preds[m][mask], oof_probs[m][mask])
            per_subject_rows.append(
                {
                    "prep_mode": prep_mode,
                    "participant_id": int(pid),
                    "setup": setup_map[pid],
                    "n_windows": int(np.sum(mask)),
                    "model": m,
                    **met,
                }
            )
    per_subject_df = pd.DataFrame(per_subject_rows)

    # Tabela resumo por modelo (media +/- DP entre sujeitos + metricas agregadas OOF)
    summary_rows: list[dict[str, Any]] = []
    confusion_matrices: dict[str, list[list[int]]] = {}

    for m in model_specs:
        sub_m = per_subject_df[per_subject_df["model"] == m]
        pooled = _compute_metrics(y, oof_preds[m], oof_probs[m])
        cm = confusion_matrix(y, oof_preds[m], labels=[0, 1])
        confusion_matrices[m] = cm.tolist()

        summary_rows.append(
            {
                "prep_mode": prep_mode,
                "model": m,
                "cv_strategy": cv_strategy,
                "n_subjects": len(unique_parts),
                "balanced_accuracy_mean": float(sub_m["balanced_accuracy"].mean()),
                "balanced_accuracy_std": float(sub_m["balanced_accuracy"].std(ddof=1)),
                "precision_mean": float(sub_m["precision"].mean()),
                "precision_std": float(sub_m["precision"].std(ddof=1)),
                "recall_mean": float(sub_m["recall"].mean()),
                "recall_std": float(sub_m["recall"].std(ddof=1)),
                "f1_mean": float(sub_m["f1"].mean()),
                "f1_std": float(sub_m["f1"].std(ddof=1)),
                "roc_auc_mean": float(sub_m["roc_auc"].mean()),
                "roc_auc_std": float(sub_m["roc_auc"].std(ddof=1)),
                "pooled_balanced_accuracy": pooled["balanced_accuracy"],
                "pooled_f1": pooled["f1"],
                "pooled_roc_auc": pooled["roc_auc"],
                "avg_n_features": float(np.mean(n_feats_folds)),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    # DataFrame de predicoes OOF
    oof_df = df[
        ["participant_id", "setup", "block_id", "block_type", "window_idx", "label"]
    ].copy()
    for m in model_specs:
        col_slug = m.lower().replace(" ", "_").replace("(", "").replace(")", "")
        oof_df[f"pred_{col_slug}"] = oof_preds[m]
        oof_df[f"prob_{col_slug}"] = oof_probs[m]

    # Importancia media +/- DP das variaveis ao longo dos folds
    rf_arr = np.vstack(rf_imp_folds)
    xgb_arr = np.vstack(xgb_imp_folds)
    feat_imp_df = pd.DataFrame(
        {
            "feature": feature_names,
            "rf_importance_mean": rf_arr.mean(axis=0),
            "rf_importance_std": rf_arr.std(axis=0, ddof=1) if len(rf_arr) > 1 else 0.0,
            "xgb_importance_mean": xgb_arr.mean(axis=0),
            "xgb_importance_std": xgb_arr.std(axis=0, ddof=1) if len(xgb_arr) > 1 else 0.0,
            "selected_rate_rf": (rf_arr > 0).mean(axis=0),
        }
    ).sort_values("rf_importance_mean", ascending=False)

    return {
        "summary_df": summary_df,
        "per_subject_df": per_subject_df,
        "confusion_matrices": confusion_matrices,
        "oof_df": oof_df,
        "feature_importances_df": feat_imp_df,
        "avg_n_features": float(np.mean(n_feats_folds)),
    }


def compute_wilcoxon_pairwise_tests(
    per_subject_df: pd.DataFrame,
    metrics: tuple[str, ...] = ("balanced_accuracy", "f1", "roc_auc"),
) -> pd.DataFrame:
    """Executa teste de Wilcoxon pareado entre todos os pares de modelos com correcao de Holm."""
    models = per_subject_df["model"].unique().tolist()
    rows: list[dict[str, Any]] = []

    for metric in metrics:
        piv = per_subject_df.pivot(index="participant_id", columns="model", values=metric)
        metric_rows: list[dict[str, Any]] = []
        for m_a, m_b in combinations(models, 2):
            pair = piv[[m_a, m_b]].dropna()
            diff = pair[m_a].to_numpy() - pair[m_b].to_numpy()
            if len(diff) == 0 or np.allclose(diff, 0.0):
                stat, p_val = 0.0, 1.0
            else:
                res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
                stat, p_val = float(res.statistic), float(res.pvalue)
            metric_rows.append(
                {
                    "metric": metric,
                    "model_a": m_a,
                    "model_b": m_b,
                    "n_pairs": len(diff),
                    "mean_diff_a_minus_b": float(np.mean(diff)) if len(diff) else np.nan,
                    "median_diff_a_minus_b": float(np.median(diff)) if len(diff) else np.nan,
                    "wilcoxon_stat": stat,
                    "p_value": p_val,
                }
            )

        # Correcao de Holm-Bonferroni por metrica
        m_tests = len(metric_rows)
        order = np.argsort([r["p_value"] for r in metric_rows])
        running_max = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, metric_rows[idx]["p_value"] * (m_tests - rank))
            running_max = max(running_max, adj)
            metric_rows[idx]["p_value_holm"] = running_max
            metric_rows[idx]["significant_005_holm"] = bool(running_max < 0.05)

        rows.extend(metric_rows)

    return pd.DataFrame(rows)


def fit_and_save_best_model(
    df: pd.DataFrame,
    best_model_name: str,
    prep_mode: str = "selection",
    fast_grid: bool = False,
    output_path: Path = BEST_MODEL_PATH,
) -> Pipeline:
    """Ajusta o melhor modelo no conjunto completo com tuning agrupado por sujeito e salva."""
    feature_names = get_feature_columns(df)
    X = df[feature_names].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=np.int32)
    groups = df["participant_id"].to_numpy(dtype=np.int32)

    model_specs = get_model_specs(fast_grid=fast_grid)
    estimator, param_grid = model_specs[best_model_name]

    best_params = _tune_models_on_train_fold(
        X,
        y,
        groups,
        {best_model_name: (estimator, param_grid)},
        prep_mode=prep_mode,
        inner_splits=min(GROUP_KFOLD_SPLITS, len(np.unique(groups))),
    )[best_model_name]

    prep_pipe = build_preprocessing_pipeline(mode=prep_mode)
    full_steps = list(prep_pipe.steps) + [("clf", clone(estimator).set_params(**best_params))]
    final_pipeline = Pipeline(full_steps)
    final_pipeline.fit(X, y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model_name": best_model_name,
        "prep_mode": prep_mode,
        "best_params": best_params,
        "feature_names": feature_names,
        "pipeline": final_pipeline,
    }
    joblib.dump(artifact, output_path)
    logger.success(f"Melhor modelo ({best_model_name}) salvo em: {output_path}")
    return final_pipeline


def _write_experiment_summary_md(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    per_subject_df: pd.DataFrame,
    wilcoxon_df: pd.DataFrame,
    pca_summary_df: pd.DataFrame | None,
    feat_imp_df: pd.DataFrame,
    confusion_matrices: dict[str, list[list[int]]],
    cv_strategy: str,
    audit_path: Path = DATA_AUDIT_JSON_PATH,
    exclusion_log_path: Path = EXCLUSION_LOG_PATH,
    out_path: Path = EXPERIMENT_SUMMARY_MD_PATH,
) -> None:
    """Gera relatorio estruturado em portugues com tabelas prontas para o artigo."""
    lines: list[str] = [
        "# Relatorio de Resultados Experimentais — Base CLAS",
        "",
        (
            "Este documento consolida os numeros exatos obtidos pelo pipeline CRISP-DM para "
            "preenchimento das Secoes 3 (Resultados), 4 (Discussao) e 5 (Conclusoes) do artigo."
        ),
        "",
        "## 1. Auditoria da Base e Exclusoes (Fases 2 e 3 do CRISP-DM)",
        "",
    ]

    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                (
                    f"- Pastas de participantes encontradas em `Participants/`: **{audit['participant_dirs_found']}** "
                    f"(itens nao-padrao ignorados: `{audit['non_standard_entries_ignored']}`)"
                ),
                (
                    f"- Participantes com metadados em `Block_details/`: **{audit['participants_with_block_details']}** "
                    f"(ausente: `{audit['participants_missing_block_details']}`)"
                ),
                f"- Divisao por protocolo: **Setup1 = {audit['setup1_participants']}**, **Setup2 = {audit['setup2_participants']}**",
                f"- Total de blocos-alvo (Baseline, Neutral, Math, Stroop, IQ): **{audit['total_target_blocks']}**",
                f"- Blocos-alvo excluidos por Qualidade == 3 (sinal inutilizavel): **{audit['target_blocks_quality3_excluded']}**",
                (
                    f"- Blocos-alvo validos apos filtro de qualidade: **{audit['target_blocks_valid_after_quality']}** "
                    f"(Baixa carga = {audit['valid_low_load_blocks']}, Alta carga = {audit['valid_high_load_blocks']})"
                ),
            ]
        )

    n_parts = df["participant_id"].nunique()
    n_low = int((df["label"] == 0).sum())
    n_high = int((df["label"] == 1).sum())
    n_feats = len(get_feature_columns(df))
    lines.extend(
        [
            (
                f"- **Dataset final para modelagem**: **{len(df)}** janelas de 30 s (sobreposicao 50%) "
                f"de **{n_parts}** participantes, com **{n_feats}** atributos fisiologicos extraidos."
            ),
            f"  - Baixa carga cognitiva (classe 0): **{n_low}** janelas ({100.0 * n_low / len(df):.1f}%)",
            f"  - Alta carga cognitiva (classe 1): **{n_high}** janelas ({100.0 * n_high / len(df):.1f}%)",
            "",
        ]
    )

    if exclusion_log_path.exists():
        excl_df = pd.read_csv(exclusion_log_path)
        if not excl_df.empty:
            lines.append("### Resumo das Exclusoes por Motivo")
            lines.append("")
            lines.append("| Etapa | Motivo | Quantidade |")
            lines.append("|---|---|---:|")
            grp = excl_df.groupby(["stage", "reason"]).size().reset_index(name="count")
            for r in grp.itertuples(index=False):
                lines.append(f"| {r.stage} | `{r.reason}` | {r.count} |")
            lines.append("")

    # Tabela principal de desempenho
    lines.extend(
        [
            f"## 2. Comparacao dos Algoritmos ({cv_strategy.upper()} Inter-Sujeitos — Media ± DP por Participante)",
            "",
            "| Algoritmo | Acuracia Balanceada | Precisao | Revocacao | F1-score | ROC-AUC |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in summary_df.itertuples(index=False):
        lines.append(
            f"| {r.model} | "
            f"{r.balanced_accuracy_mean:.4f} ± {r.balanced_accuracy_std:.4f} | "
            f"{r.precision_mean:.4f} ± {r.precision_std:.4f} | "
            f"{r.recall_mean:.4f} ± {r.recall_std:.4f} | "
            f"{r.f1_mean:.4f} ± {r.f1_std:.4f} | "
            f"{r.roc_auc_mean:.4f} ± {r.roc_auc_std:.4f} |"
        )
    lines.append("")

    # Matrizes de confusao
    lines.extend(["### Matrizes de Confusao Agregadas (Out-of-Fold)", ""])
    lines.append(
        "| Algoritmo | TN (Baixa->Baixa) | FP (Baixa->Alta) | FN (Alta->Baixa) | TP (Alta->Alta) |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for model_name, cm in confusion_matrices.items():
        tn, fp = cm[0]
        fn, tp = cm[1]
        lines.append(f"| {model_name} | {tn} | {fp} | {fn} | {tp} |")
    lines.append("")

    # Desempenho por protocolo Setup1 vs Setup2
    lines.extend(
        ["### Desempenho por Protocolo Experimental (Setup1 vs Setup2 — Acuracia Balanceada)", ""]
    )
    lines.append("| Algoritmo | Setup1 (Part 1–11) | Setup2 (Part 12–60) |")
    lines.append("|---|---:|---:|")
    for m in summary_df["model"]:
        s1 = per_subject_df[
            (per_subject_df["model"] == m) & (per_subject_df["setup"] == "Setup1")
        ]["balanced_accuracy"]
        s2 = per_subject_df[
            (per_subject_df["model"] == m) & (per_subject_df["setup"] == "Setup2")
        ]["balanced_accuracy"]
        s1_str = f"{s1.mean():.4f} ± {s1.std(ddof=1):.4f}" if len(s1) > 1 else "N/A"
        s2_str = f"{s2.mean():.4f} ± {s2.std(ddof=1):.4f}" if len(s2) > 1 else "N/A"
        lines.append(f"| {m} | {s1_str} | {s2_str} |")
    lines.append("")

    # Teste de Wilcoxon pareado
    lines.extend(
        [
            "## 3. Teste Estatistico de Wilcoxon Pareado (Acuracia Balanceada por Participante)",
            "",
            "| Modelo A | Modelo B | Dif. Media (A - B) | Estatistica W | p-valor | p-valor (Holm) | Signif. (α=0,05) |",
            "|---|---|---:|---:|---:|---:|:---:|",
        ]
    )
    w_ba = wilcoxon_df[wilcoxon_df["metric"] == "balanced_accuracy"]
    for r in w_ba.itertuples(index=False):
        sig = "Sim" if r.significant_005_holm else "Nao"
        lines.append(
            f"| {r.model_a} | {r.model_b} | {r.mean_diff_a_minus_b:+.4f} | "
            f"{r.wilcoxon_stat:.1f} | {r.p_value:.4g} | {r.p_value_holm:.4g} | {sig} |"
        )
    lines.append("")

    # Ablacao PCA vs Selecao de atributos
    if pca_summary_df is not None and not pca_summary_df.empty:
        lines.extend(
            [
                "## 4. Comparacao Alternativa: Selecao de Atributos vs PCA (95% Variancia)",
                "",
                "| Algoritmo | Selecao (Acur. Bal.) | PCA (Acur. Bal.) | Selecao (ROC-AUC) | PCA (ROC-AUC) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for m in summary_df["model"]:
            if m == "Baseline":
                continue
            r_sel = summary_df[summary_df["model"] == m].iloc[0]
            r_pca = pca_summary_df[pca_summary_df["model"] == m].iloc[0]
            lines.append(
                f"| {m} | {r_sel['balanced_accuracy_mean']:.4f} ± {r_sel['balanced_accuracy_std']:.4f} | "
                f"{r_pca['balanced_accuracy_mean']:.4f} ± {r_pca['balanced_accuracy_std']:.4f} | "
                f"{r_sel['roc_auc_mean']:.4f} ± {r_sel['roc_auc_std']:.4f} | "
                f"{r_pca['roc_auc_mean']:.4f} ± {r_pca['roc_auc_std']:.4f} |"
            )
        lines.append("")

    # Top-10 atributos mais importantes
    lines.extend(
        [
            "## 5. Top 10 Atributos Mais Importantes (Media ± DP entre Folds LOSO)",
            "",
            "| Atributo | Importancia RF | Importancia XGBoost | Taxa de Selecao (%) |",
            "|---|---:|---:|---:|",
        ]
    )
    for r in feat_imp_df.head(10).itertuples(index=False):
        lines.append(
            f"| `{r.feature}` | {r.rf_importance_mean:.4f} ± {r.rf_importance_std:.4f} | "
            f"{r.xgb_importance_mean:.4f} ± {r.xgb_importance_std:.4f} | "
            f"{100.0 * r.selected_rate_rf:.1f}% |"
        )
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.success(f"Relatorio resumido salvo em: {out_path}")


@app.command()
def main(
    features_path: Path = typer.Option(
        FEATURES_PARQUET_PATH, help="Caminho da tabela de atributos extraidos (.parquet ou .csv)."
    ),
    cv_strategy: str = typer.Option(
        "loso", help="Estrategia de validacao externa: 'loso' (padrao) ou 'groupkfold'."
    ),
    run_pca_ablation: bool = typer.Option(
        True, help="Executa comparacao alternativa com PCA (95% variancia)."
    ),
    fast_grid: bool = typer.Option(
        False, help="Usa grade reduzida de hiperparametros para testes rapidos."
    ),
    n_jobs: int = typer.Option(-1, help="Numero de processos paralelos para os folds externos."),
) -> None:
    """Treina, avalia sob validacao inter-sujeitos e compara estatisticamente os modelos."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = (
        pd.read_parquet(features_path)
        if features_path.suffix == ".parquet"
        else pd.read_csv(features_path)
    )

    # 1. Avaliacao principal com selecao de atributos
    res_sel = run_subject_independent_cv(
        df=df,
        cv_strategy=cv_strategy,
        prep_mode="selection",
        fast_grid=fast_grid,
        n_jobs=n_jobs,
    )
    summary_df = res_sel["summary_df"]
    per_subject_df = res_sel["per_subject_df"]
    wilcoxon_df = compute_wilcoxon_pairwise_tests(per_subject_df)

    summary_df.to_csv(MODEL_RESULTS_SUMMARY_PATH, index=False)
    per_subject_df.to_csv(PER_SUBJECT_METRICS_PATH, index=False)
    wilcoxon_df.to_csv(WILCOXON_TESTS_PATH, index=False)
    res_sel["oof_df"].to_parquet(OOF_PREDICTIONS_PATH, index=False)
    res_sel["feature_importances_df"].to_csv(FEATURE_IMPORTANCES_PATH, index=False)
    with open(CONFUSION_MATRICES_PATH, "w", encoding="utf-8") as fh:
        json.dump(res_sel["confusion_matrices"], fh, indent=2, ensure_ascii=False)

    # 2. Ablacao alternativa com PCA (Secao 2.4 do artigo)
    pca_summary_df: pd.DataFrame | None = None
    if run_pca_ablation:
        res_pca = run_subject_independent_cv(
            df=df,
            cv_strategy=cv_strategy,
            prep_mode="pca",
            fast_grid=fast_grid,
            n_jobs=n_jobs,
        )
        pca_summary_df = res_pca["summary_df"]
        pca_summary_df.to_csv(PCA_ABLATION_SUMMARY_PATH, index=False)

    # 3. Seleciona e treina o melhor modelo supervisionado para inferencia futura
    non_baseline = summary_df[summary_df["model"] != "Baseline"].sort_values(
        "balanced_accuracy_mean", ascending=False
    )
    best_model_name = str(non_baseline.iloc[0]["model"])
    best_ba = float(non_baseline.iloc[0]["balanced_accuracy_mean"])
    logger.info(
        f"Melhor algoritmo por acuracia balanceada media ({cv_strategy.upper()}): "
        f"{best_model_name} ({best_ba:.4f})"
    )

    fit_and_save_best_model(
        df=df,
        best_model_name=best_model_name,
        prep_mode="selection",
        fast_grid=fast_grid,
        output_path=BEST_MODEL_PATH,
    )

    # 4. Gera resumo em Markdown pronto para o artigo
    _write_experiment_summary_md(
        df=df,
        summary_df=summary_df,
        per_subject_df=per_subject_df,
        wilcoxon_df=wilcoxon_df,
        pca_summary_df=pca_summary_df,
        feat_imp_df=res_sel["feature_importances_df"],
        confusion_matrices=res_sel["confusion_matrices"],
        cv_strategy=cv_strategy,
    )

    logger.success("Modelagem, avaliacao estatistica e exportacao de relatorios concluidas.")


if __name__ == "__main__":
    app()
