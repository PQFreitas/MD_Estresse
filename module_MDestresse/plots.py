"""Geracao de figuras academicas em portugues (300 DPI) para o artigo."""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve
import typer

from module_MDestresse.config import (
    CONFUSION_MATRICES_PATH,
    DATA_AUDIT_SUMMARY_PATH,
    FEATURE_IMPORTANCES_PATH,
    FEATURES_PARQUET_PATH,
    FIGURES_DIR,
    MODEL_RESULTS_SUMMARY_PATH,
    OOF_PREDICTIONS_PATH,
    PCA_ABLATION_SUMMARY_PATH,
    PER_SUBJECT_METRICS_PATH,
    WILCOXON_TESTS_PATH,
)

matplotlib.use("Agg")

app = typer.Typer(help="Gera todas as figuras de resultados em reports/figures/.")

PALETTE = ["#7f8c8d", "#2980b9", "#8e44ad", "#27ae60", "#e67e22"]


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
        }
    )


def plot_data_quality_and_windows(
    audit_df: pd.DataFrame, features_df: pd.DataFrame, out_path: Path
) -> None:
    """Figura 1: Distribuicao de qualidade dos blocos-alvo e janelas validas por tarefa."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    target = audit_df[audit_df["is_target_block"]]
    q_data = []
    for mod, col in [("ECG", "ecg_quality"), ("EDA", "eda_quality"), ("PPG", "ppg_quality")]:
        vc = target[col].value_counts()
        for q_val, q_lbl in [(1, "1 (Bom)"), (2, "2 (Moderado)"), (3, "3 (Inutilizavel)")]:
            q_data.append({"Modalidade": mod, "Qualidade": q_lbl, "Blocos": int(vc.get(q_val, 0))})
    q_df = pd.DataFrame(q_data)
    sns.barplot(
        data=q_df,
        x="Modalidade",
        y="Blocos",
        hue="Qualidade",
        palette=["#27ae60", "#f39c12", "#c0392b"],
        ax=axes[0],
    )
    axes[0].set_title("Qualidade dos Sinais nos Blocos-Alvo (n = 826)")
    axes[0].set_ylabel("Numero de Blocos")
    axes[0].set_ylim(0, max(q_df["Blocos"]) * 1.18)
    axes[0].legend(
        title="Indice de Qualidade", loc="upper left", frameon=True, ncol=3, fontsize=8.5
    )

    task_order = ["Baseline", "Neutral", "Math Test", "Stroop Test", "IQ Test"]
    task_counts = features_df.groupby(["block_type", "label"]).size().reset_index(name="Janelas")
    task_counts["Classe"] = task_counts["label"].map({0: "Baixa carga (0)", 1: "Alta carga (1)"})
    sns.barplot(
        data=task_counts,
        x="block_type",
        y="Janelas",
        hue="Classe",
        order=task_order,
        palette={"Baixa carga (0)": "#3498db", "Alta carga (1)": "#e74c3c"},
        dodge=False,
        ax=axes[1],
    )
    axes[1].set_title(f"Janelas Validas de 30 s por Tarefa (n = {len(features_df)})")
    axes[1].set_xlabel("Tipo de Bloco Experimental")
    axes[1].set_ylabel("Numero de Janelas Validas")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(title="Classe", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_model_comparison(
    summary_df: pd.DataFrame, per_subject_df: pd.DataFrame, out_path: Path
) -> None:
    """Figura 2: Comparacao de Acuracia Balanceada, F1-score e ROC-AUC entre modelos."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    model_order = summary_df["model"].tolist()

    # Painel A: Barras (Media +/- DP) das 3 metricas principais
    metrics_map = [
        ("balanced_accuracy", "Acuracia Balanceada"),
        ("f1", "F1-score"),
        ("roc_auc", "ROC-AUC"),
    ]
    x = np.arange(len(model_order))
    width = 0.25
    colors = ["#2980b9", "#27ae60", "#8e44ad"]
    for idx, (m_key, m_label) in enumerate(metrics_map):
        means = summary_df[f"{m_key}_mean"].to_numpy()
        stds = summary_df[f"{m_key}_std"].to_numpy()
        axes[0].bar(
            x + (idx - 1) * width,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            label=m_label,
            color=colors[idx],
            alpha=0.88,
        )
    axes[0].axhline(0.5, color="#c0392b", linestyle="--", linewidth=1.0, label="Acaso (0,50)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_order, rotation=20, ha="right")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Escore (Media ± DP inter-sujeitos)")
    axes[0].set_title("Desempenho Medio por Algoritmo")
    axes[0].legend(loc="lower right", frameon=True, fontsize=9)

    # Painel B: Distribuicao por participante da Acuracia Balanceada
    sns.boxplot(
        data=per_subject_df,
        x="model",
        y="balanced_accuracy",
        order=model_order,
        palette=PALETTE[: len(model_order)],
        hue="model",
        legend=False,
        width=0.55,
        fliersize=0,
        ax=axes[1],
    )
    sns.stripplot(
        data=per_subject_df,
        x="model",
        y="balanced_accuracy",
        order=model_order,
        color="#2c3e50",
        alpha=0.35,
        size=3.5,
        jitter=0.18,
        ax=axes[1],
    )
    axes[1].axhline(0.5, color="#c0392b", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Acuracia Balanceada por Participante")
    axes[1].set_title("Distribuicao Inter-Sujeitos (Acuracia Balanceada)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].set_ylim(0.2, 1.05)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_matrices(
    confusion_matrices: dict[str, list[list[int]]], out_path: Path
) -> None:
    """Figura 3: Matrizes de confusao lado a lado para os 4 algoritmos supervisionados."""
    models = [m for m in confusion_matrices if m != "Baseline"]
    fig, axes = plt.subplots(1, len(models), figsize=(4.0 * len(models), 3.8))
    if len(models) == 1:
        axes = [axes]

    labels = ["Baixa", "Alta"]
    for ax, model_name in zip(axes, models):
        cm = np.asarray(confusion_matrices[model_name], dtype=np.int64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.array(
            [[f"{cm[i, j]}\n({100.0 * cm_norm[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
        )
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(model_name)
        ax.set_xlabel("Classe Predita")
        ax.set_ylabel("Classe Real")

    fig.suptitle(
        "Matrizes de Confusao Agregadas (Out-of-Fold Inter-Sujeitos)", y=1.03, fontsize=13
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_roc_curves(oof_df: pd.DataFrame, summary_df: pd.DataFrame, out_path: Path) -> None:
    """Figura 4: Curvas ROC agregadas (out-of-fold) de todos os modelos."""
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    y_true = oof_df["label"].to_numpy()

    for idx, model_name in enumerate(summary_df["model"].tolist()):
        slug = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        prob_col = f"prob_{slug}"
        if prob_col not in oof_df.columns:
            continue
        y_prob = oof_df[prob_col].to_numpy()
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = roc_auc_score(y_true, y_prob)
        ls = "--" if model_name == "Baseline" else "-"
        lw = 1.4 if model_name == "Baseline" else 2.2
        ax.plot(
            fpr,
            tpr,
            linestyle=ls,
            linewidth=lw,
            color=PALETTE[idx % len(PALETTE)],
            label=f"{model_name} (AUC = {auc_val:.3f})",
        )

    ax.plot(
        [0, 1], [0, 1], color="#95a5a6", linestyle=":", linewidth=1.2, label="Aleatoria (0,500)"
    )
    ax.set_xlabel("Taxa de Falsos Positivos (1 - Especificidade)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (Sensibilidade)")
    ax.set_title("Curvas ROC Agregadas (Validacao Inter-Sujeitos)")
    ax.legend(loc="lower right", frameon=True)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_feature_importance(feat_imp_df: pd.DataFrame, out_path: Path, top_k: int = 15) -> None:
    """Figura 5: Top-15 atributos mais importantes (Random Forest ao longo dos folds)."""
    top_df = feat_imp_df.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    y_pos = np.arange(len(top_df))

    ax.barh(
        y_pos,
        top_df["rf_importance_mean"].to_numpy(),
        xerr=top_df["rf_importance_std"].to_numpy(),
        color="#27ae60",
        alpha=0.85,
        capsize=3,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_df["feature"].tolist())
    ax.set_xlabel("Importancia Media ± DP (Random Forest nos Folds de Validacao)")
    ax.set_title(f"Top {top_k} Atributos Fisiologicos Mais Relevantes")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_wilcoxon_heatmap(wilcoxon_df: pd.DataFrame, models: list[str], out_path: Path) -> None:
    """Figura 6: Matriz de p-valores corrigidos (Holm) do teste de Wilcoxon pareado."""
    w_ba = wilcoxon_df[wilcoxon_df["metric"] == "balanced_accuracy"]
    n = len(models)
    mat = np.ones((n, n), dtype=np.float64)
    idx_map = {m: i for i, m in enumerate(models)}

    for r in w_ba.itertuples(index=False):
        i, j = idx_map[r.model_a], idx_map[r.model_b]
        mat[i, j] = r.p_value_holm
        mat[j, i] = r.p_value_holm

    mask = np.eye(n, dtype=bool)
    annot = np.empty((n, n), dtype=object)
    for i in range(n):
        for j in range(n):
            if i == j:
                annot[i, j] = "—"
            elif mat[i, j] < 0.001:
                annot[i, j] = "<0,001*"
            elif mat[i, j] < 0.05:
                annot[i, j] = f"{mat[i, j]:.3f}*"
            else:
                annot[i, j] = f"{mat[i, j]:.3f}"

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(
        mat,
        mask=mask,
        annot=annot,
        fmt="",
        cmap="RdYlGn_r",
        vmin=0.0,
        vmax=0.15,
        xticklabels=models,
        yticklabels=models,
        cbar_kws={"label": "p-valor ajustado (Holm)"},
        ax=ax,
    )
    ax.set_title("Teste de Wilcoxon Pareado — Acuracia Balanceada (* p < 0,05)")
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_pca_vs_selection(
    summary_df: pd.DataFrame, pca_summary_df: pd.DataFrame, out_path: Path
) -> None:
    """Figura 7: Comparacao entre selecao de atributos e reducao de dimensionalidade via PCA."""
    models = [m for m in summary_df["model"].tolist() if m != "Baseline"]
    x = np.arange(len(models))
    width = 0.35

    sel_vals = [
        float(summary_df.loc[summary_df["model"] == m, "balanced_accuracy_mean"].iloc[0])
        for m in models
    ]
    sel_err = [
        float(summary_df.loc[summary_df["model"] == m, "balanced_accuracy_std"].iloc[0])
        for m in models
    ]
    pca_vals = [
        float(pca_summary_df.loc[pca_summary_df["model"] == m, "balanced_accuracy_mean"].iloc[0])
        for m in models
    ]
    pca_err = [
        float(pca_summary_df.loc[pca_summary_df["model"] == m, "balanced_accuracy_std"].iloc[0])
        for m in models
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.bar(
        x - width / 2,
        sel_vals,
        width,
        yerr=sel_err,
        capsize=3,
        label="Selecao de Atributos (RF)",
        color="#2980b9",
    )
    ax.bar(
        x + width / 2,
        pca_vals,
        width,
        yerr=pca_err,
        capsize=3,
        label="PCA (95% Variancia)",
        color="#e67e22",
    )
    ax.axhline(0.5, color="#c0392b", linestyle="--", linewidth=1.0, label="Acaso (0,50)")

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15)
    ax.set_ylim(0.3, 1.08)
    ax.set_ylabel("Acuracia Balanceada (Media ± DP)")
    ax.set_title("Selecao de Atributos vs. Analise de Componentes Principais (PCA)")
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


@app.command()
def main(
    figures_dir: Path = typer.Option(FIGURES_DIR, help="Diretorio de saida das figuras."),
) -> None:
    """Gera todas as figuras do estudo a partir dos arquivos em reports/ e data/processed/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()

    audit_df = pd.read_csv(DATA_AUDIT_SUMMARY_PATH)
    features_df = pd.read_parquet(FEATURES_PARQUET_PATH)
    summary_df = pd.read_csv(MODEL_RESULTS_SUMMARY_PATH)
    per_subject_df = pd.read_csv(PER_SUBJECT_METRICS_PATH)
    wilcoxon_df = pd.read_csv(WILCOXON_TESTS_PATH)
    oof_df = pd.read_parquet(OOF_PREDICTIONS_PATH)
    feat_imp_df = pd.read_csv(FEATURE_IMPORTANCES_PATH)
    confusion_matrices = json.loads(CONFUSION_MATRICES_PATH.read_text(encoding="utf-8"))

    plot_data_quality_and_windows(
        audit_df, features_df, figures_dir / "data_quality_and_windows.png"
    )
    plot_model_comparison(summary_df, per_subject_df, figures_dir / "model_comparison_metrics.png")
    plot_confusion_matrices(confusion_matrices, figures_dir / "confusion_matrices.png")
    plot_roc_curves(oof_df, summary_df, figures_dir / "roc_curves.png")
    plot_feature_importance(feat_imp_df, figures_dir / "feature_importance.png")
    plot_wilcoxon_heatmap(
        wilcoxon_df, summary_df["model"].tolist(), figures_dir / "wilcoxon_pvalues.png"
    )

    if PCA_ABLATION_SUMMARY_PATH.exists():
        pca_summary_df = pd.read_csv(PCA_ABLATION_SUMMARY_PATH)
        plot_pca_vs_selection(summary_df, pca_summary_df, figures_dir / "pca_vs_selection.png")

    logger.success(f"Todas as figuras geradas com sucesso em: {figures_dir}")


if __name__ == "__main__":
    app()
