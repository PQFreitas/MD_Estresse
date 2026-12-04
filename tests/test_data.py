"""Testes unitarios para auditoria, parsing e pre-processamento de sinais CLAS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from module_MDestresse.config import EXPECTED_TICK_STEP, FS
from module_MDestresse.dataset import (
    apply_butterworth_filter,
    map_block_type_to_label,
    parse_block_details,
    parse_continuous_recording,
    preprocess_block_signals,
)


def test_map_block_type_to_label() -> None:
    assert map_block_type_to_label("Baseline") == 0
    assert map_block_type_to_label("Neutral") == 0
    assert map_block_type_to_label("Math Test") == 1
    assert map_block_type_to_label("Stroop Test") == 1
    assert map_block_type_to_label("IQ Test") == 1
    assert map_block_type_to_label("Video clip") is None
    assert map_block_type_to_label("Pictures") is None
    assert map_block_type_to_label("Math Test Response") is None


def test_parse_block_details_handles_trailing_comma_and_spaces(tmp_path: Path) -> None:
    csv_text = (
        "Block,Block Type, ECG File,EDA&PPG File,Length(s),EDA Quality,ECG Quality,PPG Quality,\n"
        "1,Baseline,1_ecg.csv,1_gsr_ppg_.csv, 60.02, 1.00, 2.00, 1.00,\n"
        "2,Math Test,2_ecg.csv,2_gsr_ppg_.csv, 168.92, 1.00, 1.00, 1.00,\n"
        "11,Video clip,11_ecg.csv,11_gsr_ppg_.csv, 60.00, 1.00, 1.00, 1.00,\n"
    )
    path = tmp_path / "Part5_Block_Details.csv"
    path.write_text(csv_text, encoding="utf-8")

    df = parse_block_details(path, participant_id=5)
    assert len(df) == 3
    assert df.loc[0, "setup"] == "Setup1"
    assert df.loc[0, "label"] == 0
    assert df.loc[1, "label"] == 1
    assert pd.isna(df.loc[2, "label"])
    assert df.loc[0, "ecg_quality"] == 2


def test_parse_continuous_recording_separates_text_markers(tmp_path: Path) -> None:
    csv_text = (
        "Timestamp,PythonTimestamp,ecg1,ecg2\n"
        "Start Plan\n"
        "1000,1551792330.0,-605.0,1.2\n"
        "Start Next Stimulus,\"{'fname': 'stimuli\\\\begin.png', 'duration': 60}\"\n"
        "1128,1551792330.0039,-605.0,1.5\n"
        "1256,1551792330.0078,-605.0,1.8\n"
        "Start Next Break\n"
    )
    path = tmp_path / "full_ecg.csv"
    path.write_text(csv_text, encoding="utf-8")

    df, events = parse_continuous_recording(path)
    assert len(df) == 3
    assert len(events) == 3
    assert events[1]["event"] == "Start Next Stimulus"
    assert events[1]["fname"] == "stimuli\\begin.png"
    assert df["stimulus_idx"].tolist() == [-1, 0, 0]


def test_preprocess_block_signals_converts_eda_and_detects_gaps() -> None:
    n = int(FS * 10)  # 10 segundos
    t = np.arange(n) / FS
    # Simula wrap-around de 24 bits no contador Shimmer e uma lacuna longa de 1,0 s no meio
    ticks = (2**24 - 10000 + np.arange(n) * EXPECTED_TICK_STEP) % (2**24)
    py_ts = 1551792350.0 + t

    # Remove 1 segundo de amostras no meio para testar deteccao de lacuna longa (> 0,5 s)
    keep = ~((t >= 4.0) & (t < 5.0))
    ecg_df = pd.DataFrame(
        {
            "Timestamp": ticks[keep],
            "PythonTimestamp": py_ts[keep],
            "ecg1": -605.0,
            "ecg2": np.sin(2.0 * np.pi * 1.2 * t[keep]),
        }
    )
    gsr_df = pd.DataFrame(
        {
            "Timestamp": ticks,
            "PythonTimestamp": py_ts,
            "accelx": 2000.0,
            "accely": 2500.0,
            "accelz": 2200.0,
            "ppg": 1400.0 + 50.0 * np.sin(2.0 * np.pi * 1.2 * t),
            "gsr": np.full(n, 200.0),  # 200 kOhm -> 5.0 uS
        }
    )

    out_df, stats = preprocess_block_signals(ecg_df, gsr_df, fs=FS)
    assert not out_df.empty
    assert stats["ecg_long_gaps"] == 1
    assert bool(out_df["is_long_gap"].any())
    # 1000 / 200 kOhm = 5.0 uS
    assert np.isclose(out_df["eda_us"].median(), 5.0, atol=0.1)


def test_butterworth_filter_attenuates_dc_and_high_freq() -> None:
    n = int(FS * 10)
    t = np.arange(n) / FS
    sig = 10.0 + np.sin(2.0 * np.pi * 1.5 * t) + 0.5 * np.sin(2.0 * np.pi * 80.0 * t)
    filt = apply_butterworth_filter(sig, fs=FS, cutoff=(0.5, 40.0), btype="bandpass")
    assert abs(float(np.mean(filt))) < 0.05
    # Frequencia de 1,5 Hz preservada com amplitude proxima a 1
    assert 0.85 < float(np.std(filt) * np.sqrt(2)) < 1.15
