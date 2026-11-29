"""Configuracoes centrais, caminhos e constantes metodologicas do projeto CLAS."""

from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

# Load environment variables from .env file if it exists
load_dotenv()

# ---------------------------------------------------------------------------
# Diretorios do projeto
# ---------------------------------------------------------------------------
PROJ_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CLAS_ROOT_DIR = RAW_DATA_DIR / "CLAS_Database" / "CLAS"
INTERIM_DATA_DIR = DATA_DIR / "interim"
INTERIM_BLOCKS_DIR = INTERIM_DATA_DIR / "blocks"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJ_ROOT / "models"
REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Arquivos principais gerados ao longo do fluxo CRISP-DM
DATA_AUDIT_JSON_PATH = REPORTS_DIR / "data_audit.json"
DATA_AUDIT_SUMMARY_PATH = REPORTS_DIR / "data_audit_summary.csv"
BLOCKS_METADATA_PATH = INTERIM_DATA_DIR / "blocks_metadata.csv"
FEATURES_PARQUET_PATH = PROCESSED_DATA_DIR / "features.parquet"
FEATURES_CSV_PATH = PROCESSED_DATA_DIR / "features.csv"
EXCLUSION_LOG_PATH = REPORTS_DIR / "exclusion_log.csv"

MODEL_RESULTS_SUMMARY_PATH = REPORTS_DIR / "model_results_summary.csv"
PCA_ABLATION_SUMMARY_PATH = REPORTS_DIR / "pca_ablation_summary.csv"
PER_SUBJECT_METRICS_PATH = REPORTS_DIR / "per_subject_metrics.csv"
WILCOXON_TESTS_PATH = REPORTS_DIR / "wilcoxon_tests.csv"
CONFUSION_MATRICES_PATH = REPORTS_DIR / "confusion_matrices.json"
FEATURE_IMPORTANCES_PATH = REPORTS_DIR / "feature_importances.csv"
OOF_PREDICTIONS_PATH = REPORTS_DIR / "oof_predictions.parquet"
EXPERIMENT_SUMMARY_MD_PATH = REPORTS_DIR / "experiment_summary.md"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"

# ---------------------------------------------------------------------------
# Constantes metodologicas (alinhadas ao artigo e a documentacao da base CLAS)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# Aquisicao Shimmer3 (Markova et al., 2019)
FS = 256.0  # Frequencia de amostragem nominal (Hz)
SHIMMER_CLOCK_HZ = 32768.0  # Relogio interno Shimmer3 (ticks/s)
EXPECTED_TICK_STEP = 128  # 32768 / 256 = 128 ticks por amostra

# Filtragem digital (Butterworth ordem 4, fase zero sosfiltfilt)
FILTER_ORDER = 4
ECG_BANDPASS_HZ = (0.5, 40.0)
PPG_BANDPASS_HZ = (0.5, 5.0)
EDA_LOWPASS_HZ = 3.0
EDA_TONIC_LOWPASS_HZ = 0.05

# Qualidade, lacunas e artefatos
# Escala empirica em Block_details: 1 = bom, 2 = moderado/ruidoso, 3 = inutilizavel
MAX_VALID_QUALITY = 2
MAX_INTERP_GAP_SEC = 0.5  # Lacunas <= 0,5 s interpoladas linearmente; > 0,5 s rejeitadas
MAX_WINDOW_INVALID_FRAC = 0.05  # Maximo de 5% de amostras invalidas/saturadas por janela
ECG_SATURATION_VALUE = -605.0  # Valor de saturacao/eletrodo desconectado no Shimmer ECG
GSR_MIN_VALID_KOHM = 1.0  # Resistencia minima plausivel (kOhm)
GSR_MAX_VALID_KOHM = 10000.0  # Acima de 10 MOhm indica perda de contato / circuito aberto
ACCEL_MOTION_MAD_MULTIPLIER = 8.0  # Limiar robusto (mediana + k*MAD) para artefato extremo

# Segmentacao em janelas
WINDOW_SEC = 30.0
WINDOW_OVERLAP = 0.5
STEP_SEC = WINDOW_SEC * (1.0 - WINDOW_OVERLAP)
MIN_BLOCK_SEC_FOR_SINGLE_WINDOW = 29.0  # Tolerancia para blocos Neutral de ~29,98 s

# Limites fisiologicos para extracao de HRV/PRV e EDA
MIN_RR_SEC = 0.30  # 200 bpm
MAX_RR_SEC = 2.00  # 30 bpm
RR_MEDIAN_TOLERANCE = 0.25  # Desvio maximo relativo a mediana local dos intervalos
MIN_ECG_BEATS_PER_WINDOW = 15  # Minimo de batimentos validos em 30 s (>= 30 bpm)
MIN_PPG_BEATS_PER_WINDOW = 15
MIN_RR_COVERAGE_FRAC = 0.70  # Cobertura temporal minima de intervalos validos na janela
EDA_SCR_MIN_AMPLITUDE_US = 0.01  # Amplitude minima de resposta fasica SCR (uS)
EDA_SCR_MIN_DISTANCE_SEC = 1.0  # Distancia minima entre picos SCR consecutivos

# Mapeamento dos blocos experimentais em classes de carga cognitiva (Tabela 2 do artigo)
LOW_LOAD_TYPES = frozenset({"Baseline", "Neutral"})
HIGH_LOAD_TYPES = frozenset({"Math Test", "Stroop Test", "IQ Test"})
TARGET_BLOCK_TYPES = LOW_LOAD_TYPES | HIGH_LOAD_TYPES
EXCLUDED_BLOCK_TYPES = frozenset(
    {
        "Video clip",
        "Pictures",
        "Math Test Response",
        "Stroop Test Response",
        "IQ Test Response",
    }
)
CLASS_LABELS = {0: "Baixa carga cognitiva", 1: "Alta carga cognitiva"}

# Protocolos experimentais (Setup1 vs Setup2)
SETUP1_MAX_PARTICIPANT_ID = 11

# Selecao de atributos e modelagem
VARIANCE_THRESHOLD = 1e-5
CORRELATION_THRESHOLD = 0.95
PCA_VARIANCE_RATIO = 0.95
INNER_CV_SPLITS = 3
GROUP_KFOLD_SPLITS = 5

# Configura loguru compativel com tqdm
try:
    from tqdm import tqdm

    logger.remove()
    logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True, level="INFO")
except ModuleNotFoundError:
    pass
