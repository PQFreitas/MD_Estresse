# Resumo dos Resultados — Identificação de Estados de Carga Cognitiva na Base CLAS

Este documento consolida todos os resultados experimentais obtidos pelo fluxo CRISP-DM implementado em `module_MDestresse/`, servindo de base direta para a equipe preencher as **Seções 3 (Resultados), 4 (Discussão) e 5 (Conclusões)** do artigo.

---

## 1. Auditoria da Base CLAS, Pré-processamento e Exclusões

Embora a documentação textual da CLAS mencione 62 voluntários recrutados inicialmente, a inspeção direta do repositório público (`data/raw/CLAS_Database/CLAS/`) revelou:

- **Participantes disponíveis**: 60 pastas (`Part1` a `Part60`), além de dois itens não-padrão ignorados (`Part25 - Copy` e `Sample.zip`).
- **Metadados oficiais (`Block_details`)**: presentes para **59 participantes** (`Setup1` = 10 participantes; `Setup2` = 49 participantes). O participante `Part4` não possui arquivo em `Block_details/` e apresenta gravações truncadas, confirmando o total de 59 sujeitos reportado no artigo original da base (Markova et al., 2019).
- **Total de blocos registrados**: 2.183 blocos no total, sendo **1.357 fora da tarefa principal** (`Video clip`: 944, `Pictures`: 236, respostas de autoavaliação `* Response`: 177) e **826 blocos-alvo** (14 por participante):
  - **Baixa carga cognitiva (classe `0`)**: `Baseline` (59 blocos) e `Neutral` (590 blocos).
  - **Alta carga cognitiva (classe `1`)**: `Math Test` (59 blocos), `Stroop Test` (59 blocos) e `IQ Test` / lógica (59 blocos).
- **Escala empírica de qualidade (`Block_details`)**: verificada diretamente nos sinais reais (`1` = bom, `2` = moderado/ruidoso, `3` = inutilizável — ECG saturado em `-605,00` ou EDA em circuito aberto `> 10.000 kΩ`).
- **Sinais e pré-processamento (256 Hz)**:
  - Uso exclusivo do canal `ecg2` (`ecg1` não utilizado); conversão de resistência GSR ($\text{k}\Omega$) para condutância EDA ($\mu\text{S} = 1000 / R_{\text{k}\Omega}$).
  - Sincronização das duas unidades Shimmer3 em grade comum de 256 Hz (com tratamento de *wrap-around* de 24 bits do relógio de 32.768 Hz); interpolação linear de lacunas curtas ($\le 0,5\text{ s}$) e descarte de janelas com lacunas longas ($> 0,5\text{ s}$).
  - Filtragem Butterworth de ordem 4 com fase zero (`sosfiltfilt`): ECG 0,5–40 Hz, PPG 0,5–5 Hz, EDA passa-baixa 3 Hz (tônica 0,05 Hz e fásica residual).
  - Segmentação em **janelas de 30 s com sobreposição de 50%** (passo de 15 s), aceitando blocos `Neutral` entre 29,0 s e 30,5 s como uma janela completa e descartando blocos curtos `< 29,0 s`.

### Tabela 1 — Fluxo de Filtragem e Exclusões Documentadas

| Etapa | Motivo da Exclusão | Quantidade |
| --- | --- | ---: |
| Pré-processamento de blocos | Qualidade 3 no ECG (`ecg_q3`, sinal saturado) | 15 blocos |
| Pré-processamento de blocos | Qualidade 3 na EDA (`eda_q3`, perda de contato) | 43 blocos |
| Segmentação em janelas | Bloco com duração `< 29,0 s` (concentrado no `Setup1`) | 15 blocos |
| Qualidade por janela | Presença de lacuna longa (`> 0,5 s`) | 11 janelas |
| Qualidade por janela | Fração inválida `> 5%` no ECG | 12 janelas |
| Qualidade por janela | Fração inválida `> 5%` na EDA | 46 janelas |
| Qualidade por janela | Menos de 15 batimentos ECG válidos ou cobertura RR `< 70%` | 85 janelas |
| Artefato de movimento | Desvio-padrão da aceleração dinâmica local `> 13,93` (mediana + 8 MAD) | 330 janelas |
| Completude por participante | Participantes sem ambas as classes após filtragem (`Part41` e `Part46`) | 2 sujeitos (39 janelas) |

### Conjunto Final para Modelagem

- **Participantes finais**: **56** (todos com registros válidos nas duas classes).
- **Total de janelas de 30 s**: **2.400** (**33 atributos fisiológicos** extraídos por janela; média de ~10 atributos selecionados por fold após remoção de baixa variância, alta correlação $\ge 0,95$ e seleção por importância do Random Forest).
  - **Baixa carga cognitiva (classe 0)**: **485 janelas** (20,2%).
  - **Alta carga cognitiva (classe 1)**: **1.915 janelas** (79,8%).

---

## 2. Comparação dos Algoritmos (Validação Inter-Sujeitos LOSO)

Todos os algoritmos foram avaliados sob as **mesmas condições**, em validação cruzada **Leave-One-Subject-Out (LOSO, 56 folds externos)** com busca em grade interna (**GroupKFold com 3 partições**). Todas as etapas dependentes de dados (imputação, padronização, seleção de atributos, ponderação de classes e ajuste de hiperparâmetros) foram ajustadas exclusivamente nos participantes de treino de cada fold.

### Tabela 2 — Desempenho por Participante (Média ± DP nos 56 Folds LOSO)

| Algoritmo | Acurácia Balanceada | Precisão | Revocação | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (Classe Majoritária) | 0,5000 ± 0,0000 | 0,7907 ± 0,0629 | 1,0000 ± 0,0000 | 0,8817 ± 0,0424 | 0,5000 ± 0,0000 |
| **Regressão Logística** | **0,6075 ± 0,1177** | 0,8223 ± 0,1868 | **0,6619 ± 0,3180** | **0,6877 ± 0,2672** | **0,7259 ± 0,1572** |
| SVM (RBF) | 0,5943 ± 0,1230 | 0,8316 ± 0,1622 | 0,6292 ± 0,3221 | 0,6628 ± 0,2717 | 0,6962 ± 0,1610 |
| XGBoost | 0,5930 ± 0,1056 | **0,8554 ± 0,1009** | 0,5796 ± 0,3025 | 0,6380 ± 0,2508 | 0,6672 ± 0,1548 |
| Random Forest | 0,5707 ± 0,0936 | 0,8341 ± 0,0945 | 0,6506 ± 0,2901 | 0,6860 ± 0,2176 | 0,6735 ± 0,1471 |

> **Nota sobre o F1-score do Baseline**: como a classe positiva (Alta carga) representa 79,8% das janelas, prever sempre a classe majoritária produz revocação = 1,00 e F1-score elevado (0,8817), mas acurácia balanceada e ROC-AUC exatamente iguais a **0,5000** (desempenho aleatório, com 0% de acerto na classe Baixa carga). Isso confirma a adequação da **Acurácia Balanceada** como métrica principal do estudo.

### Tabela 3 — Métricas Agregadas (*Out-of-Fold*) e Matrizes de Confusão (n = 2.400)

| Algoritmo | Acur. Bal. (OOF) | F1 (OOF) | ROC-AUC (OOF) | TN (Baixa→Baixa) | FP (Baixa→Alta) | FN (Alta→Baixa) | TP (Alta→Alta) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0,5000 | 0,8876 | 0,5000 | 0 (0,0%) | 485 (100,0%) | 0 (0,0%) | 1.915 (100,0%) |
| **Regressão Logística** | **0,6118** | **0,7484** | **0,6669** | 271 (55,9%) | 214 (44,1%) | 642 (33,5%) | 1.273 (66,5%) |
| SVM (RBF) | 0,5994 | 0,7204 | 0,6533 | 279 (57,5%) | 206 (42,5%) | 721 (37,7%) | 1.194 (62,3%) |
| XGBoost | 0,5942 | 0,6923 | 0,6245 | **294 (60,6%)** | 191 (39,4%) | 800 (41,8%) | 1.115 (58,2%) |
| Random Forest | 0,5755 | 0,7255 | 0,6303 | 248 (51,1%) | 237 (48,9%) | 690 (36,0%) | 1.225 (64,0%) |

### Tabela 4 — Sensibilidade por Protocolo Experimental (Acurácia Balanceada)

| Algoritmo | Setup1 (Part 1–11) | Setup2 (Part 12–60) |
| --- | ---: | ---: |
| Baseline | 0,5000 ± 0,0000 | 0,5000 ± 0,0000 |
| Regressão Logística | 0,5742 ± 0,0920 | **0,6147 ± 0,1223** |
| SVM (RBF) | 0,5566 ± 0,1025 | 0,6025 ± 0,1265 |
| Random Forest | 0,5422 ± 0,0632 | 0,5769 ± 0,0984 |
| XGBoost | **0,6046 ± 0,1186** | 0,5905 ± 0,1038 |

---

## 3. Teste Estatístico de Wilcoxon Pareado (Correção de Holm-Bonferroni)

Comparação pareada sobre a Acurácia Balanceada obtida em cada um dos 56 participantes ($\alpha = 0,05$):

| Modelo A | Modelo B | Dif. Média (A − B) | Estatística W | p-valor bruto | p-valor (Holm) | Significativo? |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| Baseline | Regressão Logística | −0,1075 | 107,0 | $7{,}17 \times 10^{-8}$ | $7{,}17 \times 10^{-7}$ | **Sim** |
| Baseline | SVM (RBF) | −0,0943 | 193,0 | $2{,}23 \times 10^{-6}$ | $1{,}78 \times 10^{-5}$ | **Sim** |
| Baseline | Random Forest | −0,0707 | 154,0 | $3{,}05 \times 10^{-6}$ | $2{,}14 \times 10^{-5}$ | **Sim** |
| Baseline | XGBoost | −0,0930 | 150,0 | $3{,}37 \times 10^{-7}$ | $3{,}03 \times 10^{-6}$ | **Sim** |
| Regressão Logística | Random Forest | +0,0368 | 385,5 | 0,0150 | 0,0899 | Não |
| Regressão Logística | SVM (RBF) | +0,0131 | 460,0 | 0,1293 | 0,6463 | Não |
| Regressão Logística | XGBoost | +0,0144 | 641,0 | 0,3821 | 0,7643 | Não |
| SVM (RBF) | Random Forest | +0,0236 | 508,0 | 0,1463 | 0,6463 | Não |
| Random Forest | XGBoost | −0,0223 | 537,5 | 0,1677 | 0,6463 | Não |
| SVM (RBF) | XGBoost | +0,0013 | 607,0 | 0,7684 | 0,7684 | Não |

**Interpretação**: todos os quatro algoritmos aprendem sinal fisiológico real e superam a linha de base com forte significância estatística ($p_{\text{Holm}} < 0,001$). Entre si, entretanto, **não houve diferença estatisticamente significativa após correção de Holm** ($p_{\text{Holm}} \ge 0,090$).

---

## 4. Comparação Alternativa: Seleção de Atributos vs. PCA (95% Variância)

| Algoritmo | Seleção (Acur. Bal.) | PCA (Acur. Bal.) | Seleção (ROC-AUC) | PCA (ROC-AUC) |
| --- | ---: | ---: | ---: | ---: |
| Regressão Logística | 0,6075 ± 0,1177 | **0,6152 ± 0,1151** | 0,7259 ± 0,1572 | **0,7338 ± 0,1403** |
| SVM (RBF) | 0,5943 ± 0,1230 | 0,6000 ± 0,1183 | 0,6962 ± 0,1610 | 0,6867 ± 0,1694 |
| Random Forest | 0,5707 ± 0,0936 | 0,6043 ± 0,0955 | 0,6735 ± 0,1471 | 0,6845 ± 0,1314 |
| XGBoost | 0,5930 ± 0,1056 | 0,6018 ± 0,1103 | 0,6672 ± 0,1548 | 0,6867 ± 0,1414 |

**Interpretação**: a redução via PCA (95% da variância explicada) trouxe ganhos modestos e consistentes de acurácia balanceada em todos os algoritmos (destaque para +3,36 p.p. no Random Forest e +0,77 p.p. na Regressão Logística), à custa da perda de interpretabilidade direta dos atributos individuais.

---

## 5. Top 10 Atributos Fisiológicos Mais Relevantes (Folds LOSO)

| Posição | Atributo | Modalidade | Importância RF (Média ± DP) | Importância XGB (Média ± DP) | Taxa de Seleção |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | `ecg_sdnn_ms` | ECG (HRV) | 0,1834 ± 0,0391 | 0,1848 ± 0,0261 | 100,0% |
| 2 | `ppg_sdnn_ms` | PPG (PRV) | 0,1487 ± 0,0261 | 0,1254 ± 0,0157 | 100,0% |
| 3 | `eda_slope` | EDA | 0,1074 ± 0,0089 | 0,1055 ± 0,0061 | 100,0% |
| 4 | `accel_dyn_std` | Acelerômetro | 0,1051 ± 0,0073 | 0,0897 ± 0,0068 | 100,0% |
| 5 | `ecg_hr_mean` | ECG (HR) | 0,1001 ± 0,0055 | 0,0868 ± 0,0070 | 100,0% |
| 6 | `accel_mag_mean` | Acelerômetro | 0,0721 ± 0,0189 | 0,0852 ± 0,0070 | 100,0% |
| 7 | `eda_tonic_mean` | EDA (SCL) | 0,0707 ± 0,0187 | 0,0745 ± 0,0128 | 98,2% |
| 8 | `ppg_abs_mean` | PPG | 0,0590 ± 0,0275 | 0,0683 ± 0,0289 | 85,7% |
| 9 | `ppg_min` | PPG | 0,0573 ± 0,0360 | 0,0620 ± 0,0382 | 73,2% |
| 10 | `ecg_abs_mean` | ECG | 0,0484 ± 0,0299 | 0,0650 ± 0,0327 | 80,4% |

Todas as quatro modalidades da CLAS (ECG, PPG, EDA e acelerômetro) contribuíram entre os atributos de maior peso, lideradas por métricas clássicas do sistema nervoso autônomo (**SDNN de ECG e PPG**, **inclinação e nível tônico de EDA** e **frequência cardíaca média**).

---

## 6. Síntese para Discussão e Conclusões do Artigo

1. **Resposta ao problema de pesquisa**: sob validação inter-sujeitos rigorosa (LOSO, 56 participantes não vistos no treino) e sem vazamento de dados, a **Regressão Logística** apresentou o melhor conjunto de métricas médias (**Acurácia Balanceada = 0,6075 ± 0,1177**; **ROC-AUC = 0,7259 ± 0,1572**; **F1 = 0,6877 ± 0,2672**), chegando a **0,6152** de acurácia balanceada e **0,7338** de ROC-AUC com PCA. Como o teste de Wilcoxon pareado não apontou superioridade estatística de modelos mais complexos (SVM-RBF, Random Forest ou XGBoost) sobre a Regressão Logística, esta destaca-se como a opção mais adequada nas condições analisadas por aliar desempenho competitivo, leveza computacional e interpretabilidade para dispositivos vestíveis.
2. **Por que o desempenho é mais modesto que estudos com validação dependente de sujeito**: estudos que avaliam classificadores na mesma pessoa ou com divisão aleatória de janelas reportam acurácias acima de 80–90%. Na validação LOSO estrita, sem calibração individual prévia, a diferença de linha de base fisiológica entre pessoas (ex.: frequência cardíaca basal e condutância da pele variam amplamente entre indivíduos) penaliza um limiar global fixo — o que explica a ROC-AUC média por participante relativamente alta (**0,7259**) acompanhada de alta dispersão na revocação (±0,32) e acurácia balanceada moderada (~61%).
3. **Importância da auditoria e do pré-processamento rigoroso**: a inspeção explícita dos dados revelou a ausência de `Part4`, arquivos duplicados (`Part25 - Copy`), 58 blocos com perda de contato/saturação (`Quality == 3`), lacunas temporais de até ~3,5 s e artefatos de movimento. Além disso, o cuidado metodológico de centralizar a aceleração dinâmica estritamente na janela de 30 s e evitar médias DC de sinais passa-banda impediu atalhos espúrios ligados à diferença de duração dos blocos (30 s no `Neutral` vs. 169–301 s nas tarefas cognitivas).
4. **Limitações e trabalhos futuros**: amostra pequena e homogênea (maioria homens jovens de 20–27 anos), desbalanceamento natural das janelas (20,2% baixa vs. 79,8% alta carga), rótulos definidos pela condição experimental (sem constituir diagnóstico clínico de estresse) e ausência de normalização por linha de base individual — estratégia promissora para trabalhos futuros em monitoramento contínuo personalizado.

---

## 7. Figuras e Arquivos de Apoio Gerados

- **Figuras (300 DPI)** em `reports/figures/`:
  1. `data_quality_and_windows.png` — Qualidade dos blocos-alvo e distribuição de janelas válidas por tarefa.
  2. `model_comparison_metrics.png` — Desempenho médio (± DP) e distribuição por participante (boxplot + pontos).
  3. `confusion_matrices.png` — Matrizes de confusão agregadas (*out-of-fold*).
  4. `roc_curves.png` — Curvas ROC agregadas de todos os modelos vs. linha aleatória.
  5. `feature_importance.png` — Top 15 atributos fisiológicos mais relevantes.
  6. `wilcoxon_pvalues.png` — Matriz de p-valores ajustados (Holm) do teste de Wilcoxon pareado.
  7. `pca_vs_selection.png` — Comparação entre Seleção de Atributos (RF) e PCA (95%).
- **Tabelas brutas**: `reports/model_results_summary.csv`, `reports/per_subject_metrics.csv`, `reports/wilcoxon_tests.csv`, `reports/pca_ablation_summary.csv`, `reports/feature_importances.csv`, `reports/exclusion_log.csv`, `reports/data_audit.json`.
- **Modelo salvo**: `models/best_model.joblib` (Regressão Logística).
