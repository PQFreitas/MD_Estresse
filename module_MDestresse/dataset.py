"""Auditoria, ingestao e pre-processamento dos sinais fisiologicos da base CLAS.

Implementa as fases de Entendimento dos Dados (CRISP-DM Fase 2) e Preparacao dos Dados
(CRISP-DM Fase 3 - parte de sinais), incluindo:
- Auditoria completa de participantes, protocolos (Setup1 vs Setup2) e qualidade dos blocos.
- Parsing de registros continuos com marcadores textuais (full_ecg.csv / full_gsr_ppg.csv).
- Resolucao e alinhamento temporal (256 Hz) entre Shimmer3 ECG e Shimmer3 GSR+PPG.
- Conversao de resistencia GSR (kOhm) para condutancia EDA (uS).
- Deteccao de lacunas (interpolacao linear para lacunas curtas <= 0,5 s; marcacao para longas).
- Filtragem digital Butterworth de fase zero (ECG, PPG e EDA tonica/fasica).
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import re
from typing import Any

from loguru import logger
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from tqdm import tqdm
import typer

from module_MDestresse.config import (
    BLOCKS_METADATA_PATH,
    CLAS_ROOT_DIR,
    DATA_AUDIT_JSON_PATH,
    DATA_AUDIT_SUMMARY_PATH,
    ECG_BANDPASS_HZ,
    ECG_SATURATION_VALUE,
    EDA_LOWPASS_HZ,
    EDA_TONIC_LOWPASS_HZ,
    EXCLUDED_BLOCK_TYPES,
    FILTER_ORDER,
    FS,
    GSR_MAX_VALID_KOHM,
    GSR_MIN_VALID_KOHM,
    HIGH_LOAD_TYPES,
    INTERIM_BLOCKS_DIR,
    LOW_LOAD_TYPES,
    MAX_INTERP_GAP_SEC,
    MAX_VALID_QUALITY,
    PPG_BANDPASS_HZ,
    REPORTS_DIR,
    SETUP1_MAX_PARTICIPANT_ID,
    SHIMMER_CLOCK_HZ,
    TARGET_BLOCK_TYPES,
)

app = typer.Typer(help="Auditoria e pre-processamento dos dados fisiologicos da base CLAS.")

SHIMMER_TIMESTAMP_MOD = 2**24  # Contador de 24 bits a 32.768 Hz (wrap a cada 512 s)


def map_block_type_to_label(block_type: str) -> int | None:
    """Mapeia o tipo de bloco experimental para a classe binaria de carga cognitiva.

    Retorna:
        0 para baixa carga cognitiva (Baseline, Neutral),
        1 para alta carga cognitiva (Math Test, Stroop Test, IQ Test),
        None para blocos fora da tarefa principal (Video clip, Pictures, * Response).
    """
    bt = block_type.strip()
    if bt in LOW_LOAD_TYPES:
        return 0
    if bt in HIGH_LOAD_TYPES:
        return 1
    return None


def parse_block_details(csv_path: Path, participant_id: int) -> pd.DataFrame:
    """Le e limpa um arquivo Part#_Block_Details.csv (remove espacos e virgulas finais)."""
    rows: list[dict[str, Any]] = []
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for raw_row in reader:
            row = {
                k.strip(): (v.strip() if v is not None else "") for k, v in raw_row.items() if k
            }
            block_type = row.get("Block Type", "")
            if not block_type:
                continue
            rows.append(
                {
                    "participant_id": participant_id,
                    "setup": "Setup1" if participant_id <= SETUP1_MAX_PARTICIPANT_ID else "Setup2",
                    "block_id": int(float(row["Block"])),
                    "block_type": block_type,
                    "ecg_file_meta": row.get("ECG File", ""),
                    "gsr_ppg_file_meta": row.get("EDA&PPG File", ""),
                    "length_s_meta": float(row["Length(s)"]),
                    "eda_quality": int(float(row["EDA Quality"])),
                    "ecg_quality": int(float(row["ECG Quality"])),
                    "ppg_quality": int(float(row["PPG Quality"])),
                    "label": map_block_type_to_label(block_type),
                }
            )
    return pd.DataFrame(rows)


def resolve_block_files(participant_dir: Path, block_id: int) -> tuple[Path | None, Path | None]:
    """Localiza os arquivos reais de ECG e GSR/PPG em by_block/ para um dado bloco."""
    by_block_dir = participant_dir / "by_block"
    if not by_block_dir.exists():
        return None, None

    ecg_cands = sorted(by_block_dir.glob(f"{block_id}_ecg_*.csv"))
    if not ecg_cands:
        ecg_cands = sorted(by_block_dir.glob(f"{block_id}_ecg.csv"))

    gsr_cands = sorted(by_block_dir.glob(f"{block_id}_gsr_ppg_*.csv"))
    if not gsr_cands:
        gsr_cands = sorted(by_block_dir.glob(f"{block_id}_gsr_ppg.csv"))

    ecg_path = ecg_cands[0] if len(ecg_cands) == 1 else None
    gsr_path = gsr_cands[0] if len(gsr_cands) == 1 else None
    return ecg_path, gsr_path


def parse_continuous_recording(
    csv_path: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Faz o parsing de full_ecg.csv ou full_gsr_ppg.csv separando marcadores textuais.

    Os arquivos continuos da CLAS inserem linhas de eventos textuais diretamente na coluna
    Timestamp (ex.: 'Start Plan', 'Start Next Stimulus,"{...}"', 'Start Next Break').

    Retorna:
        (df_signals, events): DataFrame com amostras numericas anotadas com stimulus_index
        e lista de eventos textuais encontrados.
    """
    events: list[dict[str, Any]] = []
    numeric_rows: list[list[Any]] = []
    header: list[str] = []
    current_stim_idx = -1
    current_stim_fname = ""

    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = [col.strip() for col in next(reader)]
        expected_cols = len(header)

        for line_no, parts in enumerate(reader, start=2):
            if not parts:
                continue
            first = parts[0].strip()
            if first.startswith("Start") or not first.lstrip("-").isdigit():
                meta: dict[str, Any] = {}
                if len(parts) > 1 and parts[1].strip().startswith("{"):
                    try:
                        meta = ast.literal_eval(parts[1].strip())
                    except (ValueError, SyntaxError):
                        meta = {"raw": parts[1].strip()}
                if first == "Start Next Stimulus":
                    current_stim_idx += 1
                    current_stim_fname = str(meta.get("fname", ""))
                events.append(
                    {
                        "line_no": line_no,
                        "sample_row_idx": len(numeric_rows),
                        "event": first,
                        "stimulus_idx": current_stim_idx,
                        "fname": current_stim_fname,
                        "meta": meta,
                    }
                )
            elif len(parts) >= expected_cols:
                try:
                    row_vals = [float(p) for p in parts[:expected_cols]]
                    row_vals.append(current_stim_idx)
                    numeric_rows.append(row_vals)
                except ValueError:
                    events.append(
                        {
                            "line_no": line_no,
                            "sample_row_idx": len(numeric_rows),
                            "event": "unparsed_row",
                            "stimulus_idx": current_stim_idx,
                            "fname": current_stim_fname,
                            "meta": {"raw": ",".join(parts)},
                        }
                    )

    df = pd.DataFrame(numeric_rows, columns=[*header, "stimulus_idx"])
    if not df.empty:
        df["Timestamp"] = df["Timestamp"].astype(np.int64)
        df["stimulus_idx"] = df["stimulus_idx"].astype(np.int32)
    return df, events


def _unwrap_shimmer_timestamps(raw_ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Desenrola o contador Shimmer de 24 bits (32.768 Hz) e calcula intervalos em segundos."""
    ts = np.asarray(raw_ts, dtype=np.int64)
    if len(ts) < 2:
        return np.zeros(len(ts), dtype=np.float64), np.array([], dtype=np.float64)

    diffs = np.diff(ts)
    # Corrige wrap-around do contador de 24 bits quando diff e negativo
    wrapped_diffs = np.where(diffs < 0, diffs + SHIMMER_TIMESTAMP_MOD, diffs)
    dt_sec = wrapped_diffs.astype(np.float64) / SHIMMER_CLOCK_HZ
    t_hw = np.concatenate([[0.0], np.cumsum(dt_sec)])
    return t_hw, dt_sec


def _build_stream_time_axis(
    df: pd.DataFrame,
    max_interp_gap_sec: float = MAX_INTERP_GAP_SEC,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]], dict[str, float]]:
    """Constroi eixo temporal calibrado em segundos Unix usando o relogio de hardware Shimmer.

    Usa o contador Shimmer de 32.768 Hz para espacamento preciso sem jitter de Bluetooth
    e ancora o tempo absoluto na mediana de (PythonTimestamp - t_hw).
    """
    raw_ts = df["Timestamp"].to_numpy(dtype=np.int64)
    py_ts = df["PythonTimestamp"].to_numpy(dtype=np.float64)

    # Remove eventuais timestamps duplicados consecutivos
    if len(raw_ts) > 1:
        keep_mask = np.concatenate([[True], np.diff(raw_ts) != 0])
    else:
        keep_mask = np.ones(len(raw_ts), dtype=bool)

    raw_ts = raw_ts[keep_mask]
    py_ts = py_ts[keep_mask]
    t_hw, dt_sec = _unwrap_shimmer_timestamps(raw_ts)

    # Ancoragem robusta no relogio Unix compartilhado entre as duas unidades Shimmer
    anchor = float(np.nanmedian(py_ts - t_hw))
    t_abs = anchor + t_hw

    # Identifica lacunas curtas e longas
    nominal_dt = 1.0 / FS
    short_gap_mask = (dt_sec > 1.5 * nominal_dt) & (dt_sec <= max_interp_gap_sec)
    long_gap_mask = dt_sec > max_interp_gap_sec

    long_gap_intervals: list[tuple[float, float]] = [
        (float(t_abs[idx]), float(t_abs[idx + 1])) for idx in np.flatnonzero(long_gap_mask)
    ]

    stats = {
        "n_raw_samples": len(df),
        "n_unique_samples": len(raw_ts),
        "median_dt_ms": float(np.median(dt_sec) * 1000.0) if len(dt_sec) else np.nan,
        "estimated_fs_hz": float(1.0 / np.median(dt_sec))
        if len(dt_sec) and np.median(dt_sec) > 0
        else np.nan,
        "max_gap_sec": float(np.max(dt_sec)) if len(dt_sec) else 0.0,
        "n_short_gaps": int(np.sum(short_gap_mask)),
        "n_long_gaps": int(np.sum(long_gap_mask)),
    }
    return t_abs, keep_mask, long_gap_intervals, stats


def _safe_fill_for_filter(values: np.ndarray, invalid_mask: np.ndarray) -> np.ndarray:
    """Interpola temporariamente amostras invalidas antes de aplicar filtro IIR sosfiltfilt."""
    arr = np.asarray(values, dtype=np.float64).copy()
    valid = (~invalid_mask) & np.isfinite(arr)
    if np.all(valid):
        return arr
    if not np.any(valid):
        return np.zeros_like(arr)
    idx = np.arange(len(arr))
    arr[~valid] = np.interp(idx[~valid], idx[valid], arr[valid])
    return arr


def apply_butterworth_filter(
    signal: np.ndarray,
    fs: float,
    cutoff: float | tuple[float, float],
    btype: str,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """Aplica filtro Butterworth de fase zero (sosfiltfilt) com tratamento seguro para sinais curtos."""
    arr = np.asarray(signal, dtype=np.float64)
    nyq = 0.5 * fs
    if isinstance(cutoff, tuple):
        wn: float | tuple[float, float] = (cutoff[0] / nyq, cutoff[1] / nyq)
    else:
        wn = cutoff / nyq
    sos = butter(order, wn, btype=btype, output="sos")
    # Comprimento minimo para sosfiltfilt com padlen padrao
    min_len = 3 * (2 * sos.shape[0] + 1)
    if len(arr) <= min_len:
        return arr - np.mean(arr) if btype == "bandpass" else arr.copy()
    return sosfiltfilt(sos, arr)


def preprocess_block_signals(
    ecg_df: pd.DataFrame,
    gsr_ppg_df: pd.DataFrame,
    fs: float = FS,
    max_interp_gap_sec: float = MAX_INTERP_GAP_SEC,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Alinha, limpa, sincroniza em 256 Hz e filtra os sinais de um bloco experimental."""
    t_ecg, keep_ecg, ecg_long_gaps, ecg_stats = _build_stream_time_axis(ecg_df, max_interp_gap_sec)
    t_gsr, keep_gsr, gsr_long_gaps, gsr_stats = _build_stream_time_axis(
        gsr_ppg_df, max_interp_gap_sec
    )

    ecg_clean = ecg_df.loc[keep_ecg].reset_index(drop=True)
    gsr_clean = gsr_ppg_df.loc[keep_gsr].reset_index(drop=True)

    # Intersecao temporal entre as duas unidades Shimmer
    t_start = max(float(t_ecg[0]), float(t_gsr[0]))
    t_end = min(float(t_ecg[-1]), float(t_gsr[-1]))
    if t_end <= t_start:
        return pd.DataFrame(), {"sync_error": "no_temporal_overlap"}

    n_samples = int(np.floor((t_end - t_start) * fs)) + 1
    t_common = t_start + np.arange(n_samples, dtype=np.float64) / fs

    # --- Extracao dos canais brutos (ecg1 nao e utilizado conforme documentacao) ---
    ecg2_raw = ecg_clean["ecg2"].to_numpy(dtype=np.float64)
    ppg_raw = gsr_clean["ppg"].to_numpy(dtype=np.float64)
    gsr_kohm_raw = gsr_clean["gsr"].to_numpy(dtype=np.float64)
    ax_raw = gsr_clean["accelx"].to_numpy(dtype=np.float64)
    ay_raw = gsr_clean["accely"].to_numpy(dtype=np.float64)
    az_raw = gsr_clean["accelz"].to_numpy(dtype=np.float64)

    # --- Mascaras de amostras invalidas/saturadas nos fluxos originais ---
    ecg_invalid_src = (~np.isfinite(ecg2_raw)) | (np.abs(ecg2_raw - ECG_SATURATION_VALUE) < 1e-3)
    ppg_invalid_src = (~np.isfinite(ppg_raw)) | (ppg_raw <= 0.0)
    eda_invalid_src = (
        (~np.isfinite(gsr_kohm_raw))
        | (gsr_kohm_raw < GSR_MIN_VALID_KOHM)
        | (gsr_kohm_raw > GSR_MAX_VALID_KOHM)
    )

    # Conversao de resistencia eletrodermica (kOhm) para condutancia (uS = 1000 / R_kOhm)
    eda_us_src = np.where(
        eda_invalid_src, np.nan, 1000.0 / np.where(eda_invalid_src, 1.0, gsr_kohm_raw)
    )

    # Preenche temporariamente para interpolacao na grade comum 256 Hz
    ecg2_interp_src = _safe_fill_for_filter(ecg2_raw, ecg_invalid_src)
    ppg_interp_src = _safe_fill_for_filter(ppg_raw, ppg_invalid_src)
    eda_interp_src = _safe_fill_for_filter(eda_us_src, eda_invalid_src)
    ax_interp_src = _safe_fill_for_filter(ax_raw, ~np.isfinite(ax_raw))
    ay_interp_src = _safe_fill_for_filter(ay_raw, ~np.isfinite(ay_raw))
    az_interp_src = _safe_fill_for_filter(az_raw, ~np.isfinite(az_raw))

    # Reamostragem para a grade temporal comum (256 Hz)
    ecg_sync = np.interp(t_common, t_ecg, ecg2_interp_src)
    ppg_sync = np.interp(t_common, t_gsr, ppg_interp_src)
    eda_sync = np.interp(t_common, t_gsr, eda_interp_src)
    ax_sync = np.interp(t_common, t_gsr, ax_interp_src)
    ay_sync = np.interp(t_common, t_gsr, ay_interp_src)
    az_sync = np.interp(t_common, t_gsr, az_interp_src)

    # Projeta mascaras de invalidade e lacunas longas para a grade comum
    is_ecg_invalid = np.interp(t_common, t_ecg, ecg_invalid_src.astype(np.float64)) > 0.5
    is_ppg_invalid = np.interp(t_common, t_gsr, ppg_invalid_src.astype(np.float64)) > 0.5
    is_eda_invalid = np.interp(t_common, t_gsr, eda_invalid_src.astype(np.float64)) > 0.5

    is_long_gap = np.zeros(n_samples, dtype=bool)
    for gap_start, gap_end in [*ecg_long_gaps, *gsr_long_gaps]:
        is_long_gap |= (t_common >= gap_start) & (t_common <= gap_end)

    # --- Filtragem digital Butterworth (fase zero) ---
    # Remove offset DC antes do passa-banda para eliminar transientes de borda nos blocos curtos
    ecg_centered = ecg_sync - float(np.median(ecg_sync))
    ppg_centered = ppg_sync - float(np.median(ppg_sync))
    ecg_filt = apply_butterworth_filter(ecg_centered, fs, ECG_BANDPASS_HZ, btype="bandpass")
    ppg_filt = apply_butterworth_filter(ppg_centered, fs, PPG_BANDPASS_HZ, btype="bandpass")
    eda_filt = apply_butterworth_filter(eda_sync, fs, EDA_LOWPASS_HZ, btype="lowpass")
    eda_tonic = apply_butterworth_filter(eda_filt, fs, EDA_TONIC_LOWPASS_HZ, btype="lowpass")
    eda_phasic = eda_filt - eda_tonic

    # Magnitude do vetor de aceleracao (3 eixos); componente dinamica e calculada por janela
    accel_mag = np.sqrt(ax_sync**2 + ay_sync**2 + az_sync**2)

    out_df = pd.DataFrame(
        {
            "time_sec": (t_common - t_start).astype(np.float32),
            "ecg_filt": ecg_filt.astype(np.float32),
            "ppg_filt": ppg_filt.astype(np.float32),
            "eda_us": eda_filt.astype(np.float32),
            "eda_tonic": eda_tonic.astype(np.float32),
            "eda_phasic": eda_phasic.astype(np.float32),
            "accelx": ax_sync.astype(np.float32),
            "accely": ay_sync.astype(np.float32),
            "accelz": az_sync.astype(np.float32),
            "accel_mag": accel_mag.astype(np.float32),
            "is_long_gap": is_long_gap,
            "is_ecg_invalid": is_ecg_invalid,
            "is_ppg_invalid": is_ppg_invalid,
            "is_eda_invalid": is_eda_invalid,
        }
    )

    block_stats = {
        "duration_sync_sec": float(t_end - t_start),
        "n_samples_sync": int(n_samples),
        "ecg_fs_est": ecg_stats["estimated_fs_hz"],
        "gsr_fs_est": gsr_stats["estimated_fs_hz"],
        "ecg_short_gaps": ecg_stats["n_short_gaps"],
        "gsr_short_gaps": gsr_stats["n_short_gaps"],
        "ecg_long_gaps": ecg_stats["n_long_gaps"],
        "gsr_long_gaps": gsr_stats["n_long_gaps"],
        "max_gap_sec": max(ecg_stats["max_gap_sec"], gsr_stats["max_gap_sec"]),
        "frac_long_gap": float(np.mean(is_long_gap)),
        "frac_ecg_invalid": float(np.mean(is_ecg_invalid)),
        "frac_ppg_invalid": float(np.mean(is_ppg_invalid)),
        "frac_eda_invalid": float(np.mean(is_eda_invalid)),
    }
    return out_df, block_stats


def audit_clas_dataset(
    clas_root: Path = CLAS_ROOT_DIR,
    verify_continuous_sample: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Executa auditoria completa da base CLAS e retorna tabela de blocos + resumo JSON."""
    bd_dir = clas_root / "Block_details"
    parts_dir = clas_root / "Participants"

    if not bd_dir.exists() or not parts_dir.exists():
        raise FileNotFoundError(f"Estrutura CLAS nao encontrada em: {clas_root}")

    # Identifica pastas de participantes validas vs itens nao-padrao
    part_ids: list[int] = []
    non_standard_entries: list[str] = []
    for entry in sorted(parts_dir.iterdir(), key=lambda p: p.name):
        m = re.match(r"^Part(\d+)$", entry.name)
        if entry.is_dir() and m:
            part_ids.append(int(m.group(1)))
        else:
            non_standard_entries.append(entry.name)
    part_ids.sort()

    # Le todos os Block_details disponiveis
    bd_dfs: list[pd.DataFrame] = []
    bd_ids: list[int] = []
    for pid in part_ids:
        bd_path = bd_dir / f"Part{pid}_Block_Details.csv"
        if bd_path.exists():
            bd_ids.append(pid)
            df_bd = parse_block_details(bd_path, pid)
            pdir = parts_dir / f"Part{pid}"
            ecg_paths: list[str] = []
            gsr_paths: list[str] = []
            for bnum in df_bd["block_id"]:
                ep, gp = resolve_block_files(pdir, int(bnum))
                ecg_paths.append(str(ep.relative_to(clas_root)) if ep else "")
                gsr_paths.append(str(gp.relative_to(clas_root)) if gp else "")
            df_bd["ecg_relpath"] = ecg_paths
            df_bd["gsr_ppg_relpath"] = gsr_paths
            df_bd["files_resolved"] = (df_bd["ecg_relpath"] != "") & (
                df_bd["gsr_ppg_relpath"] != ""
            )
            df_bd["is_target_block"] = df_bd["block_type"].isin(TARGET_BLOCK_TYPES)
            df_bd["quality_ok"] = (
                (df_bd["ecg_quality"] <= MAX_VALID_QUALITY)
                & (df_bd["eda_quality"] <= MAX_VALID_QUALITY)
                & (df_bd["ppg_quality"] <= MAX_VALID_QUALITY)
            )
            bd_dfs.append(df_bd)

    all_blocks_df = pd.concat(bd_dfs, ignore_index=True)
    missing_block_details = sorted(set(part_ids) - set(bd_ids))

    # Verificacao cruzada opcional do parser de arquivos continuos (full_ecg / full_gsr_ppg)
    continuous_check: dict[str, Any] = {}
    if verify_continuous_sample and bd_ids:
        sample_pid = bd_ids[0]
        sample_ecg = parts_dir / f"Part{sample_pid}" / "full_ecg.csv"
        sample_gsr = parts_dir / f"Part{sample_pid}" / "full_gsr_ppg.csv"
        if sample_ecg.exists() and sample_gsr.exists():
            df_c_ecg, ev_ecg = parse_continuous_recording(sample_ecg)
            df_c_gsr, ev_gsr = parse_continuous_recording(sample_gsr)
            continuous_check = {
                "sample_participant": sample_pid,
                "full_ecg_numeric_rows": len(df_c_ecg),
                "full_ecg_event_markers": len(ev_ecg),
                "full_gsr_ppg_numeric_rows": len(df_c_gsr),
                "full_gsr_ppg_event_markers": len(ev_gsr),
            }

    target_df = all_blocks_df[all_blocks_df["is_target_block"]]
    valid_target_df = target_df[target_df["quality_ok"] & target_df["files_resolved"]]

    participants_both_classes = (
        valid_target_df.groupby("participant_id")["label"].nunique().eq(2).sum()
    )

    audit_report: dict[str, Any] = {
        "clas_root": str(clas_root),
        "participant_dirs_found": len(part_ids),
        "non_standard_entries_ignored": non_standard_entries,
        "participants_with_block_details": len(bd_ids),
        "participants_missing_block_details": missing_block_details,
        "setup1_participants": int(
            all_blocks_df.loc[all_blocks_df["setup"] == "Setup1", "participant_id"].nunique()
        ),
        "setup2_participants": int(
            all_blocks_df.loc[all_blocks_df["setup"] == "Setup2", "participant_id"].nunique()
        ),
        "total_blocks_all_types": len(all_blocks_df),
        "total_target_blocks": len(target_df),
        "excluded_non_target_blocks": int(
            all_blocks_df["block_type"].isin(EXCLUDED_BLOCK_TYPES).sum()
        ),
        "target_blocks_quality3_excluded": int((~target_df["quality_ok"]).sum()),
        "target_blocks_valid_after_quality": len(valid_target_df),
        "valid_low_load_blocks": int((valid_target_df["label"] == 0).sum()),
        "valid_high_load_blocks": int((valid_target_df["label"] == 1).sum()),
        "participants_with_both_classes_after_quality": int(participants_both_classes),
        "block_type_counts": {
            k: int(v) for k, v in all_blocks_df["block_type"].value_counts().items()
        },
        "quality_distribution_target_blocks": {
            "ecg": {
                str(k): int(v)
                for k, v in target_df["ecg_quality"].value_counts().sort_index().items()
            },
            "eda": {
                str(k): int(v)
                for k, v in target_df["eda_quality"].value_counts().sort_index().items()
            },
            "ppg": {
                str(k): int(v)
                for k, v in target_df["ppg_quality"].value_counts().sort_index().items()
            },
        },
        "continuous_parser_check": continuous_check,
    }
    return all_blocks_df, audit_report


@app.command()
def main(
    clas_root: Path = typer.Option(CLAS_ROOT_DIR, help="Diretorio raiz da base CLAS."),
    output_blocks_dir: Path = typer.Option(
        INTERIM_BLOCKS_DIR, help="Diretorio de saida para blocos pre-processados."
    ),
    metadata_out: Path = typer.Option(
        BLOCKS_METADATA_PATH, help="Caminho do CSV de metadados dos blocos."
    ),
    audit_json_out: Path = typer.Option(
        DATA_AUDIT_JSON_PATH, help="Caminho do relatorio de auditoria JSON."
    ),
    audit_csv_out: Path = typer.Option(
        DATA_AUDIT_SUMMARY_PATH, help="Caminho do CSV completo de auditoria de blocos."
    ),
    max_quality: int = typer.Option(
        MAX_VALID_QUALITY, help="Qualidade maxima aceita (1=bom, 2=moderado, 3=ruim)."
    ),
) -> None:
    """Executa auditoria da base CLAS e pre-processa todos os blocos-alvo validos."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_blocks_dir.mkdir(parents=True, exist_ok=True)
    metadata_out.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Iniciando auditoria da base CLAS em: {clas_root}")
    all_blocks_df, audit_report = audit_clas_dataset(clas_root=clas_root)

    audit_csv_out.parent.mkdir(parents=True, exist_ok=True)
    all_blocks_df.to_csv(audit_csv_out, index=False)
    with open(audit_json_out, "w", encoding="utf-8") as fh:
        json.dump(audit_report, fh, indent=2, ensure_ascii=False)

    logger.info(
        f"Auditoria concluida: {audit_report['participants_with_block_details']} participantes "
        f"(ausentes em Block_details: {audit_report['participants_missing_block_details']}), "
        f"{audit_report['total_target_blocks']} blocos-alvo, "
        f"{audit_report['target_blocks_valid_after_quality']} blocos validos (Qualidade <= {max_quality})."
    )

    # Seleciona blocos-alvo com arquivos resolvidos e qualidade aceitavel
    target_df = all_blocks_df[all_blocks_df["is_target_block"]].copy()
    records: list[dict[str, Any]] = []

    for row in tqdm(
        target_df.itertuples(index=False), total=len(target_df), desc="Pre-processando blocos"
    ):
        rec = row._asdict()
        quality_pass = (
            row.ecg_quality <= max_quality
            and row.eda_quality <= max_quality
            and row.ppg_quality <= max_quality
        )

        if not row.files_resolved:
            rec["status"] = "excluded_missing_files"
            rec["parquet_path"] = ""
            records.append(rec)
            continue

        if not quality_pass:
            reasons = []
            if row.ecg_quality > max_quality:
                reasons.append("ecg_q3")
            if row.eda_quality > max_quality:
                reasons.append("eda_q3")
            if row.ppg_quality > max_quality:
                reasons.append("ppg_q3")
            rec["status"] = f"excluded_quality:{'+'.join(reasons)}"
            rec["parquet_path"] = ""
            records.append(rec)
            continue

        ecg_path = clas_root / row.ecg_relpath
        gsr_path = clas_root / row.gsr_ppg_relpath

        try:
            ecg_df = pd.read_csv(ecg_path)
            gsr_df = pd.read_csv(gsr_path)
            proc_df, stats = preprocess_block_signals(ecg_df, gsr_df, fs=FS)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"Erro ao processar Part{row.participant_id} bloco {row.block_id}: {exc}"
            )
            rec["status"] = f"excluded_parse_error:{type(exc).__name__}"
            rec["parquet_path"] = ""
            records.append(rec)
            continue

        if proc_df.empty:
            rec["status"] = f"excluded_sync_failed:{stats.get('sync_error', 'empty')}"
            rec["parquet_path"] = ""
            records.append(rec)
            continue

        parquet_name = f"part{row.participant_id:02d}_blk{row.block_id:02d}.parquet"
        parquet_path = output_blocks_dir / parquet_name
        proc_df.to_parquet(parquet_path, index=False)

        rec["status"] = "ok"
        rec["parquet_path"] = str(parquet_path.relative_to(output_blocks_dir.parent))
        rec.update(stats)
        records.append(rec)

    meta_df = pd.DataFrame(records)
    meta_df.to_csv(metadata_out, index=False)

    n_ok = int((meta_df["status"] == "ok").sum())
    n_excl = int((meta_df["status"] != "ok").sum())
    logger.success(
        f"Pre-processamento concluido: {n_ok} blocos salvos em {output_blocks_dir}, "
        f"{n_excl} blocos excluidos. Metadados em {metadata_out}."
    )


if __name__ == "__main__":
    app()
