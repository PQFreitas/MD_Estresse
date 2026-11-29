# MD_Estresse — Identificação de Estados de Carga Cognitiva na Base CLAS

Pipeline computacional reprodutível segundo o processo **CRISP-DM** referente ao artigo *"Identificação de Estados de Carga Cognitiva e Estresse por Sinais Fisiológicos e Aprendizado de Máquina"*.

## Estrutura do Projeto

- `module_MDestresse/config.py`: caminhos, sementes e constantes fisiológicas/metodológicas.
- `module_MDestresse/dataset.py`: auditoria da base CLAS, parser de arquivos contínuos (`full_*.csv`), sincronização em 256 Hz, conversão GSR (kΩ → μS), tratamento de lacunas e filtragem Butterworth (ECG, PPG e EDA).
- `module_MDestresse/features.py`: segmentação em janelas de 30 s (sobreposição de 50%), extração de atributos de HRV, PRV, EDA, acelerômetro e estatísticas gerais, com registro completo de exclusões.
- `module_MDestresse/modeling/transformers.py`: transformadores `scikit-learn` sem vazamento de dados (`CorrelationFilter`, `RFImportanceSelector`, `BalancedXGBClassifier`).
- `module_MDestresse/modeling/train.py`: validação inter-sujeitos aninhada (**LOSO** padrão ou **GroupKFold**), busca em grade interna, comparação dos 4 algoritmos + Baseline + ablação com PCA e teste de Wilcoxon pareado com correção de Holm-Bonferroni.
- `module_MDestresse/modeling/predict.py`: inferência com o melhor modelo salvo (`models/best_model.joblib`).
- `module_MDestresse/plots.py`: geração de 7 figuras acadêmicas (300 DPI) em `reports/figures/`.
- `module_MDestresse/pipeline.py`: CLI unificada para executar todo o fluxo ponta a ponta.

## Como Executar

```bash
# 1. Criar ambiente virtual e instalar dependencias
make create_environment
make requirements

# 2. Executar testes automatizados e lint
make test
make lint

# 3. Executar pipeline CRISP-DM completo (auditoria -> preparo -> atributos -> treino -> figuras)
make pipeline

# Ou executar etapas individuais:
make data
make features
make train
make plots

# Opcional: usar GroupKFold (5 folds) em vez de LOSO
.venv/bin/python -m module_MDestresse.modeling.train --cv-strategy groupkfold
```

## Principais Artefatos Gerados

- `reports/experiment_summary.md`: resumo consolidado em português pronto para preencher as Seções 3, 4 e 5 do artigo.
- `reports/data_audit.json` e `reports/data_audit_summary.csv`: auditoria completa dos participantes e blocos.
- `reports/exclusion_log.csv`: log detalhado de todos os blocos e janelas excluídos por motivo.
- `reports/model_results_summary.csv`, `reports/per_subject_metrics.csv`, `reports/wilcoxon_tests.csv`, `reports/pca_ablation_summary.csv`, `reports/feature_importances.csv`.
- `reports/figures/*.png`: gráficos prontos para publicação (300 DPI).
- `models/best_model.joblib`: melhor pipeline treinado para inferência.
