"""Segmentacao em janelas de 30 s e extracao de atributos fisiologicos (CRISP-DM Fase 3).

Para cada bloco pre-processado em 256 Hz:
- Segmenta em janelas de 30 segundos com 50% de sobreposicao (passo de 15 s).
- Aplica criterios objetivos de exclusao por janela (lacunas longas, amostras invalidas,
  artefato extremo de movimento e insuficiencia de batimentos validos), registrando todas
  as exclusoes em reports/exclusion_log.csv.
- Extrai atributos de HRV (ECG), PRV (PPG), EDA (tonico, fasico SCR e inclinacao),
  acelerometro (magnitude e variacao dinamica) e estatisticas gerais de cada sinal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from tqdm import tqdm
import typer

from module_MDestresse.config import (
    ACCEL_MOTION_MAD_MULTIPLIER,
    BLOCKS_METADATA_PATH,
    EDA_SCR_MIN_AMPLITUDE_US,
    EDA_SCR_MIN_DISTANCE_SEC,
    EXCLUSION_LOG_PATH,
    FEATURES_CSV_PATH,
    FEATURES_PARQUET_PATH,
    FS,
    INTERIM_DATA_DIR,
    MAX_RR_SEC,
    MAX_WINDOW_INVALID_FRAC,
    MIN_BLOCK_SEC_FOR_SINGLE_WINDOW,
    MIN_ECG_BEATS_PER_WINDOW,
    MIN_PPG_BEATS_PER_WINDOW,
    MIN_RR_COVERAGE_FRAC,
    MIN_RR_SEC,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    RR_MEDIAN_TOLERANCE,
    STEP_SEC,
    WINDOW_SEC,
)

app = typer.Typer(help="Segmentacao em janelas e extracao de atributos fisiologicos.")


def segment_indices(
    n_samples: int,
    fs: float = FS,
    window_sec: float = WINDOW_SEC,
    step_sec: float = STEP_SEC,
    min_single_window_sec: float = MIN_BLOCK_SEC_FOR_SINGLE_WINDOW,
) -> list[tuple[int, int]]:
    """Calcula pares (inicio, fim) para janelas deslizantes de 30 s com 50% de sobreposicao.

    Blocos entre min_single_window_sec (29,0 s) e window_sec (30,0 s) geram uma unica janela
    completa (evitando perder blocos Neutral de ~29,98 s). Blocos menores sao descartados.
    """
    win_len = round(window_sec * fs)
    step_len = round(step_sec * fs)
    min_len = round(min_single_window_sec * fs)

    if n_samples < min_len:
        return []
    if n_samples < win_len:
        return [(0, n_samples)]

    windows: list[tuple[int, int]] = []
    start = 0
    while start + win_len <= n_samples:
        windows.append((start, start + win_len))
        start += step_len

    # Se restar trecho final >= min_len (ex.: bloco Baseline de 59,98 s), inclui ultima janela
    if n_samples - start >= min_len:
        windows.append((start, n_samples))

    return windows


def _compute_hrv_from_peaks(
    peaks: np.ndarray,
    fs: float,
    window_duration_sec: float,
    min_beats: int,
) -> dict[str, float]:
    """Calcula HR media, intervalo medio, SDNN, RMSSD e pNN50 com filtro fisiologico de IBI."""
    nan_result = {
        "n_valid_beats": 0.0,
        "rr_coverage_frac": 0.0,
        "hr_mean": np.nan,
        "rr_mean_ms": np.nan,
        "sdnn_ms": np.nan,
        "rmssd_ms": np.nan,
        "pnn50": np.nan,
    }
    if len(peaks) < 2:
        return nan_result

    rr_sec = np.diff(peaks).astype(np.float64) / fs
    phys_mask = (rr_sec >= MIN_RR_SEC) & (rr_sec <= MAX_RR_SEC)
    if np.sum(phys_mask) < 2:
        return nan_result

    med_rr = float(np.median(rr_sec[phys_mask]))
    valid_mask = phys_mask & (np.abs(rr_sec - med_rr) <= RR_MEDIAN_TOLERANCE * med_rr)
    valid_rr = rr_sec[valid_mask]

    n_valid_beats = int(len(valid_rr) + 1)
    coverage = float(np.sum(valid_rr) / max(window_duration_sec, 1e-6))

    if n_valid_beats < min_beats or coverage < MIN_RR_COVERAGE_FRAC:
        nan_result["n_valid_beats"] = float(n_valid_beats)
        nan_result["rr_coverage_frac"] = coverage
        return nan_result

    # Diferencas sucessivas apenas entre pares de intervalos consecutivamente validos
    consec_valid = valid_mask[:-1] & valid_mask[1:]
    if np.any(consec_valid):
        succ_diff = rr_sec[1:][consec_valid] - rr_sec[:-1][consec_valid]
        rmssd_ms = float(np.sqrt(np.mean(succ_diff**2)) * 1000.0)
        pnn50 = float(np.mean(np.abs(succ_diff) > 0.050) * 100.0)
    else:
        rmssd_ms = np.nan
        pnn50 = np.nan

    rr_mean = float(np.mean(valid_rr))
    return {
        "n_valid_beats": float(n_valid_beats),
        "rr_coverage_frac": coverage,
        "hr_mean": float(60.0 / rr_mean),
        "rr_mean_ms": float(rr_mean * 1000.0),
        "sdnn_ms": float(np.std(valid_rr, ddof=1) * 1000.0),
        "rmssd_ms": rmssd_ms,
        "pnn50": pnn50,
    }


def detect_ecg_r_peaks(ecg_signal: np.ndarray, fs: float = FS) -> np.ndarray:
    """Detecta picos R em ECG usando envoltoria energetica estilo Pan-Tompkins.

    Lida automaticamente com inversao de polaridade de eletrodos (Lead I invertido)
    e refina cada pico para o extremo local consistente na janela.
    """
    sig = np.asarray(ecg_signal, dtype=np.float64)
    if len(sig) < int(fs * 2):
        return np.array([], dtype=np.int64)

    # Enfase na banda QRS (5-18 Hz)
    nyq = 0.5 * fs
    sos_qrs = butter(2, (5.0 / nyq, 18.0 / nyq), btype="bandpass", output="sos")
    qrs = sosfiltfilt(sos_qrs, sig)

    # Derivada, quadratura e integracao em janela movel de 150 ms
    diff_sig = np.diff(qrs, prepend=qrs[0])
    squared = diff_sig**2
    win_int = max(1, round(0.150 * fs))
    kernel = np.ones(win_int, dtype=np.float64) / win_int
    envelope = np.convolve(squared, kernel, mode="same")

    # Limiar adaptativo robusto
    p95 = float(np.percentile(envelope, 95))
    med = float(np.median(envelope))
    mad = float(np.median(np.abs(envelope - med)))
    height_thr = max(0.20 * p95, med + 2.0 * mad)
    if height_thr <= 0.0:
        return np.array([], dtype=np.int64)

    min_dist = round(MIN_RR_SEC * fs)
    env_peaks, _ = find_peaks(envelope, distance=min_dist, height=height_thr)
    if len(env_peaks) < 2:
        return env_peaks.astype(np.int64)

    # Determina polaridade dominante do complexo R no sinal filtrado
    search_rad = round(0.080 * fs)
    pos_vals = []
    neg_vals = []
    for p in env_peaks:
        lo = max(0, p - search_rad)
        hi = min(len(sig), p + search_rad + 1)
        seg = sig[lo:hi]
        pos_vals.append(float(np.max(seg)))
        neg_vals.append(float(np.min(seg)))
    polarity = 1.0 if abs(float(np.median(pos_vals))) >= abs(float(np.median(neg_vals))) else -1.0

    oriented = sig * polarity
    refined: list[int] = []
    for p in env_peaks:
        lo = max(0, p - search_rad)
        hi = min(len(oriented), p + search_rad + 1)
        local_idx = lo + int(np.argmax(oriented[lo:hi]))
        if not refined or (local_idx - refined[-1]) >= min_dist:
            refined.append(local_idx)
        elif oriented[local_idx] > oriented[refined[-1]]:
            refined[-1] = local_idx

    return np.asarray(refined, dtype=np.int64)


def detect_ppg_peaks(ppg_signal: np.ndarray, fs: float = FS) -> np.ndarray:
    """Detecta picos sistolicos no sinal PPG filtrado (0,5-5 Hz)."""
    sig = np.asarray(ppg_signal, dtype=np.float64)
    if len(sig) < int(fs * 2):
        return np.array([], dtype=np.int64)

    iqr = float(np.percentile(sig, 75) - np.percentile(sig, 25))
    prom = max(0.25 * iqr, 0.20 * float(np.std(sig)))
    if prom <= 0.0:
        return np.array([], dtype=np.int64)

    min_dist = round(MIN_RR_SEC * fs)
    peaks, _ = find_peaks(sig, distance=min_dist, prominence=prom)
    return peaks.astype(np.int64)


def extract_eda_features(
    eda_us: np.ndarray,
    eda_tonic: np.ndarray,
    eda_phasic: np.ndarray,
    fs: float = FS,
) -> dict[str, float]:
    """Extrai nivel tonico, respostas fasicas SCR (contagem e amplitude) e inclinacao."""
    eda = np.asarray(eda_us, dtype=np.float64)
    tonic = np.asarray(eda_tonic, dtype=np.float64)
    phasic = np.asarray(eda_phasic, dtype=np.float64)

    min_dist = round(EDA_SCR_MIN_DISTANCE_SEC * fs)
    peaks, props = find_peaks(
        phasic,
        height=EDA_SCR_MIN_AMPLITUDE_US,
        prominence=EDA_SCR_MIN_AMPLITUDE_US,
        distance=min_dist,
    )
    scr_count = len(peaks)
    scr_amp_mean = float(np.mean(props["prominences"])) if scr_count > 0 else 0.0

    # Inclinacao linear (uS/s) via regressao linear simples (OLS)
    t = np.arange(len(eda), dtype=np.float64) / fs
    t_centered = t - np.mean(t)
    denom = float(np.dot(t_centered, t_centered))
    slope = float(np.dot(t_centered, eda - np.mean(eda)) / denom) if denom > 0 else 0.0

    return {
        "eda_tonic_mean": float(np.mean(tonic)),
        "eda_tonic_std": float(np.std(tonic)),
        "eda_scr_count": float(scr_count),
        "eda_scr_amp_mean": scr_amp_mean,
        "eda_slope": slope,
    }


def extract_window_features(
    window_df: pd.DataFrame, fs: float = FS
) -> tuple[dict[str, float], str | None]:
    """Extrai o vetor completo de atributos de uma janela de 30 s.

    Retorna:
        (features_dict, rejection_reason): rejection_reason e None se a janela for valida.
    """
    n = len(window_df)
    duration_sec = n / fs

    # 1. Criterios objetivos de rejeicao por lacunas ou amostras invalidas
    if bool(window_df["is_long_gap"].any()):
        return {}, "window_long_gap"

    for col, reason in [
        ("is_ecg_invalid", "window_ecg_invalid_frac"),
        ("is_ppg_invalid", "window_ppg_invalid_frac"),
        ("is_eda_invalid", "window_eda_invalid_frac"),
    ]:
        if float(window_df[col].mean()) > MAX_WINDOW_INVALID_FRAC:
            return {}, reason

    ecg = window_df["ecg_filt"].to_numpy(dtype=np.float64)
    ppg = window_df["ppg_filt"].to_numpy(dtype=np.float64)
    eda = window_df["eda_us"].to_numpy(dtype=np.float64)
    eda_tonic = window_df["eda_tonic"].to_numpy(dtype=np.float64)
    eda_phasic = window_df["eda_phasic"].to_numpy(dtype=np.float64)
    accel_mag = window_df["accel_mag"].to_numpy(dtype=np.float64)
    # Componente dinamica estritamente local a janela de 30 s (evita vies de duracao do bloco)
    if {"accelx", "accely", "accelz"}.issubset(window_df.columns):
        ax = window_df["accelx"].to_numpy(dtype=np.float64)
        ay = window_df["accely"].to_numpy(dtype=np.float64)
        az = window_df["accelz"].to_numpy(dtype=np.float64)
        accel_dyn = np.sqrt(
            (ax - np.median(ax)) ** 2 + (ay - np.median(ay)) ** 2 + (az - np.median(az)) ** 2
        )
    else:
        accel_dyn = np.abs(accel_mag - np.median(accel_mag))

    # 2. ECG / HRV
    ecg_peaks = detect_ecg_r_peaks(ecg, fs=fs)
    ecg_hrv = _compute_hrv_from_peaks(
        ecg_peaks, fs=fs, window_duration_sec=duration_sec, min_beats=MIN_ECG_BEATS_PER_WINDOW
    )
    if np.isnan(ecg_hrv["hr_mean"]):
        return {}, "window_insufficient_ecg_beats"

    # 3. PPG / PRV
    ppg_peaks = detect_ppg_peaks(ppg, fs=fs)
    ppg_prv = _compute_hrv_from_peaks(
        ppg_peaks, fs=fs, window_duration_sec=duration_sec, min_beats=MIN_PPG_BEATS_PER_WINDOW
    )

    # 4. EDA
    eda_feats = extract_eda_features(eda, eda_tonic, eda_phasic, fs=fs)

    # 5. Acelerometro e estatisticas gerais de todos os sinais (media, dp, min, max)
    feats: dict[str, float] = {
        # HRV (ECG)
        "ecg_hr_mean": ecg_hrv["hr_mean"],
        "ecg_rr_mean_ms": ecg_hrv["rr_mean_ms"],
        "ecg_sdnn_ms": ecg_hrv["sdnn_ms"],
        "ecg_rmssd_ms": ecg_hrv["rmssd_ms"],
        "ecg_pnn50": ecg_hrv["pnn50"],
        # PRV (PPG)
        "ppg_hr_mean": ppg_prv["hr_mean"],
        "ppg_ibi_mean_ms": ppg_prv["rr_mean_ms"],
        "ppg_sdnn_ms": ppg_prv["sdnn_ms"],
        "ppg_rmssd_ms": ppg_prv["rmssd_ms"],
        "ppg_pnn50": ppg_prv["pnn50"],
        # EDA
        **eda_feats,
        # Acelerometro
        "accel_mag_mean": float(np.mean(accel_mag)),
        "accel_mag_std": float(np.std(accel_mag)),
        "accel_mag_min": float(np.min(accel_mag)),
        "accel_mag_max": float(np.max(accel_mag)),
        "accel_dyn_mean": float(np.mean(accel_dyn)),
        "accel_dyn_std": float(np.std(accel_dyn)),
        # Estatisticas gerais (ECG e PPG passam por passa-banda sem DC -> media retificada |x|)
        "ecg_abs_mean": float(np.mean(np.abs(ecg))),
        "ecg_std": float(np.std(ecg)),
        "ecg_min": float(np.min(ecg)),
        "ecg_max": float(np.max(ecg)),
        "ppg_abs_mean": float(np.mean(np.abs(ppg))),
        "ppg_std": float(np.std(ppg)),
        "ppg_min": float(np.min(ppg)),
        "ppg_max": float(np.max(ppg)),
        "eda_mean": float(np.mean(eda)),
        "eda_std": float(np.std(eda)),
        "eda_min": float(np.min(eda)),
        "eda_max": float(np.max(eda)),
    }
    return feats, None


@app.command()
def main(
    metadata_path: Path = typer.Option(
        BLOCKS_METADATA_PATH, help="CSV de metadados dos blocos pre-processados."
    ),
    interim_dir: Path = typer.Option(
        INTERIM_DATA_DIR, help="Diretorio raiz dos dados intermediarios."
    ),
    features_parquet_out: Path = typer.Option(
        FEATURES_PARQUET_PATH, help="Saida Parquet da tabela de atributos."
    ),
    features_csv_out: Path = typer.Option(
        FEATURES_CSV_PATH, help="Saida CSV da tabela de atributos."
    ),
    exclusion_log_out: Path = typer.Option(
        EXCLUSION_LOG_PATH, help="CSV com log completo de blocos e janelas excluidos."
    ),
    window_sec: float = typer.Option(WINDOW_SEC, help="Duracao da janela em segundos."),
    overlap: float = typer.Option(0.5, help="Fracao de sobreposicao entre janelas (0 a <1)."),
) -> None:
    """Segmenta blocos pre-processados em janelas de 30 s e extrai atributos fisiologicos."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    meta_df = pd.read_csv(metadata_path)
    step_sec = window_sec * (1.0 - overlap)

    feature_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, Any]] = []

    # Registra blocos ja excluidos na fase de dataset.py
    excl_blocks = meta_df[meta_df["status"] != "ok"]
    for row in excl_blocks.itertuples(index=False):
        exclusion_rows.append(
            {
                "stage": "block_preprocessing",
                "participant_id": int(row.participant_id),
                "setup": row.setup,
                "block_id": int(row.block_id),
                "block_type": row.block_type,
                "label": int(row.label),
                "window_idx": -1,
                "reason": str(row.status),
            }
        )

    valid_blocks = meta_df[meta_df["status"] == "ok"]
    logger.info(
        f"Extraindo atributos de {len(valid_blocks)} blocos validos "
        f"(janela={window_sec:.0f}s, sobreposicao={overlap * 100:.0f}%)."
    )

    for row in tqdm(
        valid_blocks.itertuples(index=False), total=len(valid_blocks), desc="Extraindo janelas"
    ):
        parquet_path = interim_dir / row.parquet_path
        block_df = pd.read_parquet(parquet_path)
        win_bounds = segment_indices(
            n_samples=len(block_df),
            fs=FS,
            window_sec=window_sec,
            step_sec=step_sec,
        )

        if not win_bounds:
            exclusion_rows.append(
                {
                    "stage": "window_segmentation",
                    "participant_id": int(row.participant_id),
                    "setup": row.setup,
                    "block_id": int(row.block_id),
                    "block_type": row.block_type,
                    "label": int(row.label),
                    "window_idx": -1,
                    "reason": "block_shorter_than_min_window",
                }
            )
            continue

        for w_idx, (s_idx, e_idx) in enumerate(win_bounds):
            w_df = block_df.iloc[s_idx:e_idx]
            feats, rej_reason = extract_window_features(w_df, fs=FS)
            if rej_reason is not None:
                exclusion_rows.append(
                    {
                        "stage": "window_quality",
                        "participant_id": int(row.participant_id),
                        "setup": row.setup,
                        "block_id": int(row.block_id),
                        "block_type": row.block_type,
                        "label": int(row.label),
                        "window_idx": w_idx,
                        "reason": rej_reason,
                    }
                )
                continue

            feature_rows.append(
                {
                    "participant_id": int(row.participant_id),
                    "setup": row.setup,
                    "block_id": int(row.block_id),
                    "block_type": row.block_type,
                    "window_idx": w_idx,
                    "window_start_sec": float(s_idx / FS),
                    "window_duration_sec": float((e_idx - s_idx) / FS),
                    "label": int(row.label),
                    **feats,
                }
            )

    feat_df = pd.DataFrame(feature_rows)

    # Filtro robusto de artefato extremo de movimento (acelerometro)
    if not feat_df.empty and "accel_dyn_std" in feat_df.columns:
        dyn_std = feat_df["accel_dyn_std"].to_numpy(dtype=np.float64)
        med_dyn = float(np.median(dyn_std))
        mad_dyn = float(np.median(np.abs(dyn_std - med_dyn)))
        motion_thr = med_dyn + ACCEL_MOTION_MAD_MULTIPLIER * max(mad_dyn, 1e-6)
        motion_outlier = feat_df["accel_dyn_std"] > motion_thr
        if motion_outlier.any():
            for row in feat_df.loc[motion_outlier].itertuples(index=False):
                exclusion_rows.append(
                    {
                        "stage": "window_motion_artifact",
                        "participant_id": int(row.participant_id),
                        "setup": row.setup,
                        "block_id": int(row.block_id),
                        "block_type": row.block_type,
                        "label": int(row.label),
                        "window_idx": int(row.window_idx),
                        "reason": f"accel_dyn_std>{motion_thr:.2f}",
                    }
                )
            feat_df = feat_df.loc[~motion_outlier].reset_index(drop=True)
            logger.info(
                f"Artefatos extremos de movimento removidos: {int(motion_outlier.sum())} janelas "
                f"(limiar accel_dyn_std > {motion_thr:.2f})."
            )

    # Garante que todos os participantes finais possuam registros nas duas classes
    cls_per_part = feat_df.groupby("participant_id")["label"].nunique()
    single_class_parts = sorted(cls_per_part[cls_per_part < 2].index.tolist())
    if single_class_parts:
        logger.warning(
            f"Participantes sem ambas as classes apos filtragem removidos da modelagem: {single_class_parts}"
        )
        mask_single = feat_df["participant_id"].isin(single_class_parts)
        for row in feat_df.loc[mask_single].itertuples(index=False):
            exclusion_rows.append(
                {
                    "stage": "participant_class_completeness",
                    "participant_id": int(row.participant_id),
                    "setup": row.setup,
                    "block_id": int(row.block_id),
                    "block_type": row.block_type,
                    "label": int(row.label),
                    "window_idx": int(row.window_idx),
                    "reason": "participant_missing_one_class",
                }
            )
        feat_df = feat_df.loc[~mask_single].reset_index(drop=True)

    feat_df.to_parquet(features_parquet_out, index=False)
    feat_df.to_csv(features_csv_out, index=False)

    excl_df = pd.DataFrame(exclusion_rows)
    excl_df.to_csv(exclusion_log_out, index=False)

    n_parts = feat_df["participant_id"].nunique()
    n_low = int((feat_df["label"] == 0).sum())
    n_high = int((feat_df["label"] == 1).sum())
    logger.success(
        f"Extracao concluida: {len(feat_df)} janelas validas de {n_parts} participantes "
        f"(Baixa carga={n_low}, Alta carga={n_high}). Log de exclusoes: {len(excl_df)} registros."
    )


if __name__ == "__main__":
    app()
