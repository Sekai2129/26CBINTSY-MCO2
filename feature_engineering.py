import pandas as pd

import config

def check_file(path):
    if not path.exists():
        raise FileNotFoundError("Cannot find " + str(path) + ". Run data_extractor.py first.")


def check_columns(data, needed, name):
    missing = []
    for column in needed:
        if column not in data.columns:
            missing.append(column)
    if len(missing) > 0:
        raise ValueError(name + " is missing these columns: " + ", ".join(missing))


def load_datasets():
    check_file(config.GAME_FEATURES_FILE)
    check_file(config.CHAMPION_STATS_FILE)
    check_file(config.MATCHUPS_FILE)

    game_features = pd.read_csv(config.GAME_FEATURES_FILE, keep_default_na=False)
    champion_stats = pd.read_csv(config.CHAMPION_STATS_FILE)
    matchups = pd.read_csv(config.MATCHUPS_FILE)
    return game_features, champion_stats, matchups


def save_champion_summary(champion_stats):
    needed = ["champion", "picks", "bans", "pick_rate", "ban_rate", "presence",
              "win_rate", "main_role"]
    check_columns(champion_stats, needed, "champion_stats.csv")

    top = champion_stats.sort_values("presence", ascending=False)
    top = top.head(config.TOP_CHAMPIONS)
    top = top[needed]
    top.to_csv(config.PROCESSED_DIR / "eda_top_champions.csv", index=False)

    print("Top " + str(config.TOP_CHAMPIONS) + " champions by presence (descriptive only):")
    print(top.to_string(index=False))


def save_matchup_summary(matchups):
    needed = ["role", "champion", "opponent", "games", "wins", "win_rate"]
    check_columns(matchups, needed, "matchups.csv")

    enough = matchups[matchups["games"] >= config.MIN_MATCHUP_GAMES]
    enough = enough.sort_values("games", ascending=False)
    enough.to_csv(config.PROCESSED_DIR / "eda_matchups.csv", index=False)

    print("Matchups with at least " + str(config.MIN_MATCHUP_GAMES) + " games: " + str(len(enough)))


def save_side_summary(game_features):
    data = game_features.copy()
    data[config.TARGET] = pd.to_numeric(data[config.TARGET], errors="coerce")
    data["blue_first_pick"] = pd.to_numeric(data["blue_first_pick"], errors="coerce")

    summary = data.groupby("blue_first_pick")[config.TARGET].agg(["count", "mean"])
    summary = summary.rename(columns={"count": "games", "mean": "blue_win_rate"})
    summary.to_csv(config.PROCESSED_DIR / "eda_side_summary.csv")

    print("Blue win rate overall: " + str(round(data[config.TARGET].mean(), 4)))
    print(summary)


def check_champion_names(data):
    # champion names that only differ by capital letters, spaces or symbols
    groups = {}
    for column in config.CHAMPION_COLUMNS:
        for name in data[column].unique():
            simple = ""
            for letter in name.lower():
                if letter.isalnum():
                    simple = simple + letter
            if simple not in groups:
                groups[simple] = set()
            groups[simple].add(name)

    found = 0
    for simple in groups:
        if len(groups[simple]) > 1:
            print("WARNING: these champion names look like the same champion: " + str(sorted(groups[simple])))
            found = found + 1
    print("Different champions found: " + str(len(groups)) + " (name warnings: " + str(found) + ")")


def build_feature_dataset(game_features):
    needed = [config.TARGET, "gameid", "blue_first_pick"] + config.CHAMPION_COLUMNS + config.BAN_COLUMNS
    check_columns(game_features, needed, "game_features.csv")

    data = game_features.copy()
    rows_before = len(data)

    # same spelling for every champion, a blank ban means no ban was made
    for column in config.CHAMPION_COLUMNS + config.BAN_COLUMNS:
        data[column] = data[column].astype(str).str.strip()
    for column in config.BAN_COLUMNS:
        data.loc[data[column] == "", column] = "NONE"

    data[config.TARGET] = pd.to_numeric(data[config.TARGET], errors="coerce")
    data["blue_first_pick"] = pd.to_numeric(data["blue_first_pick"], errors="coerce")

    # remove rows without a valid target, first pick or champion
    keep = data[config.TARGET].isin([0, 1]) & data["blue_first_pick"].isin([0, 1])
    for column in config.CHAMPION_COLUMNS:
        keep = keep & (data[column] != "")
    data = data[keep]

    # one row per match
    data = data.drop_duplicates(subset="gameid", keep="first")

    data[config.TARGET] = data[config.TARGET].astype(int)
    data["blue_first_pick"] = data["blue_first_pick"].astype(int)

    print("Rows before cleaning: " + str(rows_before))
    print("Rows after cleaning: " + str(len(data)))
    print("Rows removed: " + str(rows_before - len(data)))
    return data


def main():
    config.make_folders()
    config.check_settings()

    game_features, champion_stats, matchups = load_datasets()

    save_champion_summary(champion_stats)
    save_matchup_summary(matchups)
    save_side_summary(game_features)

    # the draft order columns (blue_pick1 to red_pick5) and the side and first pick
    # columns stay in the dataset exactly as the extractor made them
    engineered = build_feature_dataset(game_features)
    check_champion_names(engineered)

    engineered.to_csv(config.ENGINEERED_FILE, index=False)
    print("Saved " + str(config.ENGINEERED_FILE))


if __name__ == "__main__":
    main()
