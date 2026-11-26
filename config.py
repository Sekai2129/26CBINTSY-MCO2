from pathlib import Path

# folders 
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
SAVES_DIR = BASE_DIR / "saves"
EVALUATION_DIR = PROCESSED_DIR / "evaluation"

# files made by data_extractor.py
GAME_FEATURES_FILE = PROCESSED_DIR / "game_features.csv"
DRAFTS_FILE = PROCESSED_DIR / "drafts.csv"
CHAMPION_STATS_FILE = PROCESSED_DIR / "champion_stats.csv"
MATCHUPS_FILE = PROCESSED_DIR / "matchups.csv"
EXCLUDED_GAMES_FILE = PROCESSED_DIR / "excluded_games.csv"

# files made by feature_engineering.py and data_preprocessing.py
ENGINEERED_FILE = PROCESSED_DIR / "engineered_features.csv"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
VALIDATION_FILE = PROCESSED_DIR / "validation.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"
PREPROCESSOR_LR_FILE = MODELS_DIR / "preprocessor_lr.joblib"
PREPROCESSOR_RF_FILE = MODELS_DIR / "preprocessor_rf.joblib"

# files the model scripts should save (logistic_regression.py and random_forest.py)
LR_MODEL_FILE = MODELS_DIR / "logistic_regression.joblib"
RF_MODEL_FILE = MODELS_DIR / "random_forest.joblib"
LR_TUNING_FILE = MODELS_DIR / "logistic_regression_tuning.csv"
RF_TUNING_FILE = MODELS_DIR / "random_forest_tuning.csv"

REQUIRED_TUNING_COLUMNS = ["train_accuracy", "val_accuracy", "train_roc_auc", "val_roc_auc"]

# dataset settings 
SELECTED_LEAGUE = "all"
SELECTED_YEAR = "2020-2026"
FEARLESS_SCOPE = "both"
FEARLESS_START_DATE = "2025-01-01"
FEARLESS_LEAGUES = "all"

# machine learning settings
RANDOM_STATE = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
TARGET = "blue_win"
SPLIT_GROUP_COLUMN = "split_group"
SELECTION_METRIC = "roc_auc"

# overfitting and underfitting checks
OVERFIT_GAP = 0.10
UNDERFIT_MARGIN = 0.02

# descriptive analysis settings
TOP_CHAMPIONS = 20
MIN_MATCHUP_GAMES = 5

# champion roles 
ROLES = ["top", "jng", "mid", "bot", "sup"]
ROLE_NAMES = {"top": "Top", "jng": "Jungle", "mid": "Mid", "bot": "Bot", "sup": "Support"}

# columns of game_features.csv
CHAMPION_COLUMNS = []
for side in ["blue", "red"]:
    for role in ROLES:
        CHAMPION_COLUMNS.append(side + "_" + role)

BAN_COLUMNS = []
for side in ["blue", "red"]:
    for number in range(1, 6):
        BAN_COLUMNS.append(side + "_ban" + str(number))

PICK_ORDER_COLUMNS = []
for side in ["blue", "red"]:
    for number in range(1, 6):
        PICK_ORDER_COLUMNS.append(side + "_pick" + str(number))


USE_BANS = False
NUMERIC_FEATURES = ["blue_first_pick"]

METADATA_COLUMNS = ["gameid", "series_id", "split_group", "game_in_series", "date",
                    "league", "year", "split", "patch", "blue_team", "red_team",
                    "series_status", "draft_format"]

ERROR_GROUP_COLUMNS = ["draft_format", "year", "league", "blue_first_pick"]


def make_folders():
    for folder in [PROCESSED_DIR, MODELS_DIR, SAVES_DIR, EVALUATION_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def check_settings():
    total = TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO
    if abs(total - 1.0) > 0.0001:
        raise ValueError("TRAIN_RATIO, VALIDATION_RATIO and TEST_RATIO must add up to 1")
    if FEARLESS_SCOPE not in ["both", "team"]:
        raise ValueError("FEARLESS_SCOPE must be 'both' or 'team'")
    if SELECTION_METRIC not in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        raise ValueError("SELECTION_METRIC must be accuracy, precision, recall, f1 or roc_auc")
