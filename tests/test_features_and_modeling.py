"""Testes para segmentacao, extracao de atributos, transformadores sem vazamento e CV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from module_MDestresse.config import FS
from module_MDestresse.features import (
    detect_ecg_r_peaks,
    extract_eda_features,
    extract_window_features,
    segment_indices,
)
from module_MDestresse.modeling.predict import predict_from_artifact
from module_MDestresse.modeling.train import (
    compute_wilcoxon_pairwise_tests,
    fit_and_save_best_model,
    run_subject_independent_cv,
)
from module_MDestresse.modeling.transformers import (
    BalancedXGBClassifier,
    CorrelationFilter,
    RFImportanceSelector,
)


def _make_synthetic_window(
    hr_bpm: float = 75.0, n_scr: int = 3, duration_sec: float = 30.0
) -> pd.DataFrame:
    """Cria uma janela sintetica de 30 s com picos R e SCR conhecidos."""
    n = round(duration_sec * FS)
    t = np.arange(n, dtype=np.float64) / FS
    rr_sec = 60.0 / hr_bpm

    # ECG sintetico: pulsos gaussianos estreitos (15 ms) na frequencia cardiaca alvo
    ecg = np.zeros(n, dtype=np.float64)
    beat_times = np.arange(0.4, duration_sec - 0.3, rr_sec)
    for bt in beat_times:
        ecg += 1.5 * np.exp(-0.5 * ((t - bt) / 0.015) ** 2)

    # PPG sintetico: senoide suave na mesma frequencia cardiaca
    ppg = 40.0 * np.sin(2.0 * np.pi * (hr_bpm / 60.0) * t)

    # EDA sintetica: rampa tonica + n_scr picos fasicos
    eda_tonic = 4.0 + 0.02 * t
    eda_phasic = np.zeros(n, dtype=np.float64)
    for idx in range(n_scr):
        center = 5.0 + idx * 7.0
        eda_phasic += 0.25 * np.exp(-0.5 * ((t - center) / 0.6) ** 2)
    eda_us = eda_tonic + eda_phasic

    return pd.DataFrame(
        {
            "time_sec": t,
            "ecg_filt": ecg,
            "ppg_filt": ppg,
            "eda_us": eda_us,
            "eda_tonic": eda_tonic,
            "eda_phasic": eda_phasic,
            "accelx": np.full(n, 2000.0),
            "accely": np.full(n, 2500.0),
            "accelz": np.full(n, 2200.0),
            "accel_mag": np.full(n, 3800.0),
            "is_long_gap": np.zeros(n, dtype=bool),
            "is_ecg_invalid": np.zeros(n, dtype=bool),
            "is_ppg_invalid": np.zeros(n, dtype=bool),
            "is_eda_invalid": np.zeros(n, dtype=bool),
        }
    )


def test_segment_indices_overlap_and_neutral_tolerance() -> None:
    # Bloco de 60 s -> 3 janelas (0-30, 15-45, 30-60)
    w60 = segment_indices(int(60 * FS), fs=FS)
    assert len(w60) == 3

    # Bloco Neutral de 29,95 s -> aceito como 1 janela
    w2995 = segment_indices(int(29.95 * FS), fs=FS)
    assert len(w2995) == 1

    # Bloco curto de 19 s -> descartado
    w19 = segment_indices(int(19.0 * FS), fs=FS)
    assert len(w19) == 0


def test_ecg_hrv_and_eda_extraction_accuracy() -> None:
    win_df = _make_synthetic_window(hr_bpm=75.0, n_scr=3)
    peaks = detect_ecg_r_peaks(win_df["ecg_filt"].to_numpy(), fs=FS)
    assert len(peaks) >= 34

    feats, rej = extract_window_features(win_df, fs=FS)
    assert rej is None
    assert abs(feats["ecg_hr_mean"] - 75.0) < 1.5
    assert abs(feats["ppg_hr_mean"] - 75.0) < 1.5
    assert feats["eda_scr_count"] == 3.0
    assert feats["eda_slope"] > 0.01

    eda_f = extract_eda_features(
        win_df["eda_us"].to_numpy(),
        win_df["eda_tonic"].to_numpy(),
        win_df["eda_phasic"].to_numpy(),
        fs=FS,
    )
    assert eda_f["eda_scr_amp_mean"] > 0.15


def test_window_rejected_on_long_gap() -> None:
    win_df = _make_synthetic_window()
    win_df.loc[100:120, "is_long_gap"] = True
    feats, rej = extract_window_features(win_df, fs=FS)
    assert feats == {}
    assert rej == "window_long_gap"


def test_leak_free_transformers() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 6))
    # Coluna 1 identica a coluna 0 -> deve ser removida pelo CorrelationFilter
    X[:, 1] = X[:, 0] * 1.0001
    y = (X[:, 0] + X[:, 2] > 0).astype(int)

    cf = CorrelationFilter(threshold=0.95).fit(X)
    assert cf.get_support().tolist() == [True, False, True, True, True, True]
    assert cf.transform(X).shape == (120, 5)

    rfs = RFImportanceSelector(n_estimators=20, min_features=3, random_state=42).fit(X, y)
    assert rfs.transform(X).shape[1] >= 3

    xgb = BalancedXGBClassifier(n_estimators=10, max_depth=2, random_state=42).fit(X, y)
    assert xgb.predict_proba(X).shape == (120, 2)


def test_end_to_end_loso_wilcoxon_and_predict(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    rows = []
    for pid in range(1, 7):
        setup = "Setup1" if pid <= 2 else "Setup2"
        for w in range(12):
            label = 0 if w < 4 else 1
            shift = 1.2 if label == 1 else -1.2
            feats = {
                f"f{k}": float(rng.normal(loc=shift if k < 4 else 0.0, scale=1.0))
                for k in range(12)
            }
            rows.append(
                {
                    "participant_id": pid,
                    "setup": setup,
                    "block_id": 1 if label == 0 else 2,
                    "block_type": "Neutral" if label == 0 else "Math Test",
                    "window_idx": w,
                    "window_start_sec": float(w * 15),
                    "window_duration_sec": 30.0,
                    "label": label,
                    **feats,
                }
            )
    df = pd.DataFrame(rows)

    res = run_subject_independent_cv(
        df=df,
        cv_strategy="loso",
        prep_mode="selection",
        fast_grid=True,
        n_jobs=1,
        inner_splits=2,
    )
    summary_df = res["summary_df"]
    assert set(summary_df["model"]) == {
        "Baseline",
        "Regressao Logistica",
        "SVM (RBF)",
        "Random Forest",
        "XGBoost",
    }
    lr_ba = float(
        summary_df.loc[
            summary_df["model"] == "Regressao Logistica", "balanced_accuracy_mean"
        ].iloc[0]
    )
    assert lr_ba > 0.75

    w_df = compute_wilcoxon_pairwise_tests(res["per_subject_df"])
    assert not w_df.empty
    assert "p_value_holm" in w_df.columns

    model_path = tmp_path / "best_model.joblib"
    fit_and_save_best_model(
        df=df,
        best_model_name="Regressao Logistica",
        prep_mode="selection",
        fast_grid=True,
        output_path=model_path,
    )
    pred_df = predict_from_artifact(df, model_path=model_path)
    assert len(pred_df) == len(df)
    assert set(pred_df["predicted_label"]).issubset({0, 1})
