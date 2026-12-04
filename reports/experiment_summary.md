# Relatorio de Resultados Experimentais — Base CLAS

Este documento consolida os numeros exatos obtidos pelo pipeline CRISP-DM para preenchimento das Secoes 3 (Resultados), 4 (Discussao) e 5 (Conclusoes) do artigo.

## 1. Auditoria da Base e Exclusoes (Fases 2 e 3 do CRISP-DM)

- Pastas de participantes encontradas em `Participants/`: **60** (itens nao-padrao ignorados: `['Part25 - Copy', 'Sample.zip']`)
- Participantes com metadados em `Block_details/`: **59** (ausente: `[4]`)
- Divisao por protocolo: **Setup1 = 10**, **Setup2 = 49**
- Total de blocos-alvo (Baseline, Neutral, Math, Stroop, IQ): **826**
- Blocos-alvo excluidos por Qualidade == 3 (sinal inutilizavel): **58**
- Blocos-alvo validos apos filtro de qualidade: **768** (Baixa carga = 601, Alta carga = 167)
- **Dataset final para modelagem**: **2400** janelas de 30 s (sobreposicao 50%) de **56** participantes, com **33** atributos fisiologicos extraidos.
  - Baixa carga cognitiva (classe 0): **485** janelas (20.2%)
  - Alta carga cognitiva (classe 1): **1915** janelas (79.8%)

### Resumo das Exclusoes por Motivo

| Etapa | Motivo | Quantidade |
| --- | --- | ---: |
| block_preprocessing | `excluded_quality:ecg_q3` | 15 |
| block_preprocessing | `excluded_quality:eda_q3` | 43 |
| participant_class_completeness | `participant_missing_one_class` | 39 |
| window_motion_artifact | `accel_dyn_std>13.93` | 330 |
| window_quality | `window_ecg_invalid_frac` | 12 |
| window_quality | `window_eda_invalid_frac` | 46 |
| window_quality | `window_insufficient_ecg_beats` | 85 |
| window_quality | `window_long_gap` | 11 |
| window_segmentation | `block_shorter_than_min_window` | 15 |

## 2. Comparacao dos Algoritmos (LOSO Inter-Sujeitos — Media ± DP por Participante)

| Algoritmo | Acuracia Balanceada | Precisao | Revocacao | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.5000 ± 0.0000 | 0.7907 ± 0.0629 | 1.0000 ± 0.0000 | 0.8817 ± 0.0424 | 0.5000 ± 0.0000 |
| Regressao Logistica | 0.6075 ± 0.1177 | 0.8223 ± 0.1868 | 0.6619 ± 0.3180 | 0.6877 ± 0.2672 | 0.7259 ± 0.1572 |
| SVM (RBF) | 0.5943 ± 0.1230 | 0.8316 ± 0.1622 | 0.6292 ± 0.3221 | 0.6628 ± 0.2717 | 0.6962 ± 0.1610 |
| Random Forest | 0.5707 ± 0.0936 | 0.8341 ± 0.0945 | 0.6506 ± 0.2901 | 0.6860 ± 0.2176 | 0.6735 ± 0.1471 |
| XGBoost | 0.5930 ± 0.1056 | 0.8554 ± 0.1009 | 0.5796 ± 0.3025 | 0.6380 ± 0.2508 | 0.6672 ± 0.1548 |

### Matrizes de Confusao Agregadas (Out-of-Fold)

| Algoritmo | TN (Baixa->Baixa) | FP (Baixa->Alta) | FN (Alta->Baixa) | TP (Alta->Alta) |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0 | 485 | 0 | 1915 |
| Regressao Logistica | 271 | 214 | 642 | 1273 |
| SVM (RBF) | 279 | 206 | 721 | 1194 |
| Random Forest | 248 | 237 | 690 | 1225 |
| XGBoost | 294 | 191 | 800 | 1115 |

### Desempenho por Protocolo Experimental (Setup1 vs Setup2 — Acuracia Balanceada)

| Algoritmo | Setup1 (Part 1–11) | Setup2 (Part 12–60) |
| --- | ---: | ---: |
| Baseline | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 |
| Regressao Logistica | 0.5742 ± 0.0920 | 0.6147 ± 0.1223 |
| SVM (RBF) | 0.5566 ± 0.1025 | 0.6025 ± 0.1265 |
| Random Forest | 0.5422 ± 0.0632 | 0.5769 ± 0.0984 |
| XGBoost | 0.6046 ± 0.1186 | 0.5905 ± 0.1038 |

## 3. Teste Estatistico de Wilcoxon Pareado (Acuracia Balanceada por Participante)

| Modelo A | Modelo B | Dif. Media (A - B) | Estatistica W | p-valor | p-valor (Holm) | Signif. (α=0,05) |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| Baseline | Regressao Logistica | -0.1075 | 107.0 | 7.166e-08 | 7.166e-07 | Sim |
| Baseline | SVM (RBF) | -0.0943 | 193.0 | 2.229e-06 | 1.784e-05 | Sim |
| Baseline | Random Forest | -0.0707 | 154.0 | 3.05e-06 | 2.135e-05 | Sim |
| Baseline | XGBoost | -0.0930 | 150.0 | 3.367e-07 | 3.03e-06 | Sim |
| Regressao Logistica | SVM (RBF) | +0.0131 | 460.0 | 0.1293 | 0.6463 | Nao |
| Regressao Logistica | Random Forest | +0.0368 | 385.5 | 0.01498 | 0.08989 | Nao |
| Regressao Logistica | XGBoost | +0.0144 | 641.0 | 0.3821 | 0.7643 | Nao |
| SVM (RBF) | Random Forest | +0.0236 | 508.0 | 0.1463 | 0.6463 | Nao |
| SVM (RBF) | XGBoost | +0.0013 | 607.0 | 0.7684 | 0.7684 | Nao |
| Random Forest | XGBoost | -0.0223 | 537.5 | 0.1677 | 0.6463 | Nao |

## 4. Comparacao Alternativa: Selecao de Atributos vs PCA (95% Variancia)

| Algoritmo | Selecao (Acur. Bal.) | PCA (Acur. Bal.) | Selecao (ROC-AUC) | PCA (ROC-AUC) |
| --- | ---: | ---: | ---: | ---: |
| Regressao Logistica | 0.6075 ± 0.1177 | 0.6152 ± 0.1151 | 0.7259 ± 0.1572 | 0.7338 ± 0.1403 |
| SVM (RBF) | 0.5943 ± 0.1230 | 0.6000 ± 0.1183 | 0.6962 ± 0.1610 | 0.6867 ± 0.1694 |
| Random Forest | 0.5707 ± 0.0936 | 0.6043 ± 0.0955 | 0.6735 ± 0.1471 | 0.6845 ± 0.1314 |
| XGBoost | 0.5930 ± 0.1056 | 0.6018 ± 0.1103 | 0.6672 ± 0.1548 | 0.6867 ± 0.1414 |

## 5. Top 10 Atributos Mais Importantes (Media ± DP entre Folds LOSO)

| Atributo | Importancia RF | Importancia XGBoost | Taxa de Selecao (%) |
| --- | ---: | ---: | ---: |
| `ecg_sdnn_ms` | 0.1834 ± 0.0391 | 0.1848 ± 0.0261 | 100.0% |
| `ppg_sdnn_ms` | 0.1487 ± 0.0261 | 0.1254 ± 0.0157 | 100.0% |
| `eda_slope` | 0.1074 ± 0.0089 | 0.1055 ± 0.0061 | 100.0% |
| `accel_dyn_std` | 0.1051 ± 0.0073 | 0.0897 ± 0.0068 | 100.0% |
| `ecg_hr_mean` | 0.1001 ± 0.0055 | 0.0868 ± 0.0070 | 100.0% |
| `accel_mag_mean` | 0.0721 ± 0.0189 | 0.0852 ± 0.0070 | 100.0% |
| `eda_tonic_mean` | 0.0707 ± 0.0187 | 0.0745 ± 0.0128 | 98.2% |
| `ppg_abs_mean` | 0.0590 ± 0.0275 | 0.0683 ± 0.0289 | 85.7% |
| `ppg_min` | 0.0573 ± 0.0360 | 0.0620 ± 0.0382 | 73.2% |
| `ecg_abs_mean` | 0.0484 ± 0.0299 | 0.0650 ± 0.0327 | 80.4% |
