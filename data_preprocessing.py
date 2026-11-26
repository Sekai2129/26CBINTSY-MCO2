import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


def get_input_columns():
    columns = list(config.CHAMPION_COLUMNS)
    if config.USE_BANS:
        columns = columns + config.BAN_COLUMNS
    columns = columns + config.NUMERIC_FEATURES
    return columns


def get_categorical_columns():
    columns = list(config.CHAMPION_COLUMNS)
    if config.USE_BANS:
        columns = columns + config.BAN_COLUMNS
    return columns


def load_data():
    path = config.ENGINEERED_FILE
    if not path.exists():
        path = config.GAME_FEATURES_FILE
    if not path.exists():
        raise FileNotFoundError("Cannot find " + str(config.GAME_FEATURES_FILE) + ". Run data_extractor.py first.")

    data = pd.read_csv(path, keep_default_na=False)
    print("Loaded " + str(len(data)) + " rows from " + str(path))
    return data


def clean_data(data):
    needed = [config.TARGET, "gameid"] + get_input_columns()
    missing = []
    for column in needed:
        if column not in data.columns:
            missing.append(column)
    if len(missing) > 0:
        raise ValueError("The dataset is missing these columns: " + ", ".join(missing))

    data = data.copy()
    rows_before = len(data)

    data[config.TARGET] = pd.to_numeric(data[config.TARGET], errors="coerce")
    for column in config.NUMERIC_FEATURES:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    keep = data[config.TARGET].isin([0, 1])
    for column in config.NUMERIC_FEATURES:
        keep = keep & data[column].notna()
    for column in config.CHAMPION_COLUMNS:
        keep = keep & (data[column].astype(str).str.strip() != "")
    data = data[keep]
    data = data.drop_duplicates(subset="gameid", keep="first")

    # a blank ban means no ban was made
    if config.USE_BANS:
        for column in config.BAN_COLUMNS:
            data.loc[data[column] == "", column] = "NONE"

    data[config.TARGET] = data[config.TARGET].astype(int)
    print("Removed " + str(rows_before - len(data)) + " invalid or duplicate rows")
    return data.reset_index(drop=True)


def split_by_group(data):
    # all games of the same group go to the same set, so that the same series is never split up
    groups = data[config.SPLIT_GROUP_COLUMN]

    first = GroupShuffleSplit(n_splits=1, train_size=config.TRAIN_RATIO,
                              random_state=config.RANDOM_STATE)
    train_index, rest_index = next(first.split(data, groups=groups))
    train = data.iloc[train_index]
    rest = data.iloc[rest_index]

    test_share = config.TEST_RATIO / (config.VALIDATION_RATIO + config.TEST_RATIO)
    second = GroupShuffleSplit(n_splits=1, test_size=test_share,
                               random_state=config.RANDOM_STATE)
    validation_index, test_index = next(second.split(rest, groups=rest[config.SPLIT_GROUP_COLUMN]))
    validation = rest.iloc[validation_index]
    test = rest.iloc[test_index]
    return train, validation, test


def split_randomly(data):
    # fallback when there is no group column is to random split with the same Blue win share
    train, rest = train_test_split(data, train_size=config.TRAIN_RATIO,
                                   random_state=config.RANDOM_STATE, stratify=data[config.TARGET])
    test_share = config.TEST_RATIO / (config.VALIDATION_RATIO + config.TEST_RATIO)
    validation, test = train_test_split(rest, test_size=test_share,
                                        random_state=config.RANDOM_STATE, stratify=rest[config.TARGET])
    return train, validation, test


def split_data(data):
    has_groups = config.SPLIT_GROUP_COLUMN in data.columns
    if has_groups:
        has_groups = data[config.SPLIT_GROUP_COLUMN].astype(str).str.strip().ne("").all()

    if has_groups:
        train, validation, test = split_by_group(data)
        print("Split by " + config.SPLIT_GROUP_COLUMN + " (games of one series stay together)")
    else:
        train, validation, test = split_randomly(data)
        print("WARNING: no usable " + config.SPLIT_GROUP_COLUMN + " column, used a random split.")
        print("Games from the same series can end up in different sets.")
    return train, validation, test, has_groups


def check_split(train, validation, test, used_groups):
    # no game (and no group, when groups were used) may appear in two sets
    names = ["train", "validation", "test"]
    parts = [train, validation, test]
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            shared_games = set(parts[i]["gameid"]) & set(parts[j]["gameid"])
            if len(shared_games) > 0:
                raise ValueError("Some games are in both " + names[i] + " and " + names[j])
            if used_groups:
                shared_groups = set(parts[i][config.SPLIT_GROUP_COLUMN]) & set(parts[j][config.SPLIT_GROUP_COLUMN])
                if len(shared_groups) > 0:
                    raise ValueError("Some groups are in both " + names[i] + " and " + names[j])

    total = len(train) + len(validation) + len(test)
    for i in range(len(parts)):
        share = len(parts[i]) / total
        blue_share = parts[i][config.TARGET].mean()
        print(names[i].ljust(11) + str(len(parts[i])).rjust(6) + " games ("
              + str(round(share * 100, 1)) + "%), Blue win share " + str(round(blue_share, 3)))


def build_preprocessor(scale_numbers):
    if scale_numbers:
        number_step = StandardScaler()
    else:
        number_step = "passthrough"

    preprocessor = ColumnTransformer(
        [("champions", OneHotEncoder(handle_unknown="ignore"), get_categorical_columns()),
         ("numbers", number_step, config.NUMERIC_FEATURES)],
        sparse_threshold=0)
    return preprocessor


def prepare_data():
    config.make_folders()
    config.check_settings()

    data = load_data()
    data = clean_data(data)
    train, validation, test, used_groups = split_data(data)
    check_split(train, validation, test, used_groups)

    train.to_csv(config.TRAIN_FILE, index=False)
    validation.to_csv(config.VALIDATION_FILE, index=False)
    test.to_csv(config.TEST_FILE, index=False)

    # fit on the training set only
    columns = get_input_columns()
    preprocessor_lr = build_preprocessor(True)
    preprocessor_lr.fit(train[columns])
    preprocessor_rf = build_preprocessor(False)
    preprocessor_rf.fit(train[columns])

    joblib.dump(preprocessor_lr, config.PREPROCESSOR_LR_FILE)
    joblib.dump(preprocessor_rf, config.PREPROCESSOR_RF_FILE)

    print("Number of input features after encoding: " + str(len(preprocessor_lr.get_feature_names_out())))
    print("Saved the split files and the preprocessors")

    prepared = {"train": train, "validation": validation, "test": test}
    return prepared


def load_split_files():
    for path in [config.TRAIN_FILE, config.VALIDATION_FILE, config.TEST_FILE]:
        if not path.exists():
            raise FileNotFoundError("Cannot find " + str(path) + ". Run data_preprocessing.py first.")

    train = pd.read_csv(config.TRAIN_FILE, keep_default_na=False)
    validation = pd.read_csv(config.VALIDATION_FILE, keep_default_na=False)
    test = pd.read_csv(config.TEST_FILE, keep_default_na=False)
    return train, validation, test


def load_preprocessor(model_type):
    if model_type == "lr":
        path = config.PREPROCESSOR_LR_FILE
    elif model_type == "rf":
        path = config.PREPROCESSOR_RF_FILE
    else:
        raise ValueError("model_type must be 'lr' or 'rf'")

    if not path.exists():
        raise FileNotFoundError("Cannot find " + str(path) + ". Run data_preprocessing.py first.")
    return joblib.load(path)


def get_feature_names(model_type):
    preprocessor = load_preprocessor(model_type)
    return list(preprocessor.get_feature_names_out())


def load_prepared_data(model_type):
    train, validation, test = load_split_files()
    preprocessor = load_preprocessor(model_type)
    columns = get_input_columns()

    X_train = preprocessor.transform(train[columns])
    X_val = preprocessor.transform(validation[columns])
    X_test = preprocessor.transform(test[columns])

    y_train = train[config.TARGET].values
    y_val = validation[config.TARGET].values
    y_test = test[config.TARGET].values
    return X_train, y_train, X_val, y_val, X_test, y_test


if __name__ == "__main__":
    prepare_data()
