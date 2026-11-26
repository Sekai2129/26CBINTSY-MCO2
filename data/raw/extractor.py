import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime

# Fearless Draft Picker - data extractor (version 2)
# Reads Oracle's Elixir CSV files, validates every game, and writes:
#   game_features.csv   one row per validated game (main machine learning dataset)
#   drafts.csv          one row per team per validated game (picks, bans, roles, locked champions)
#   champion_stats.csv  one row per champion (for EDA only, never use as model features)
#   matchups.csv        one row per role + champion + opposing champion
#   excluded_games.csv  every game that was left out, with the reason codes
#
# Oracle's Elixir has no series id and no Fearless flag. Series are rebuilt from
# the team pair, the game number and the time between games, and every series is
# labelled "consistent" or "uncertain". Fearless is only reported as evidence.


def get_pick_info():
    # Draft order by who has first pick, not by side:
    # (is the first-pick team, nth pick of that team) -> (overall pick 1-10, enemy picks revealed)
    order = [(True, 1), (False, 1), (False, 2), (True, 2), (True, 3),
             (False, 3), (False, 4), (True, 4), (True, 5), (False, 5)]
    info = {}
    for index in range(len(order)):
        is_first = order[index][0]
        seen = 0
        for earlier in order[:index]:
            if earlier[0] != is_first:
                seen += 1
        info[order[index]] = (index + 1, seen)
    return info


def get_roles():
    return ["top", "jng", "mid", "bot", "sup"]


def get_required_columns():
    names = ["gameid", "league", "year", "date", "game", "patch", "side", "position",
             "teamname", "champion", "firstPick", "result"]
    for n in range(1, 6):
        names.append("ban%d" % n)
        names.append("pick%d" % n)
    return names


def get_optional_columns():
    return ["split", "playoffs", "datacompleteness", "teamid"]


def to_int(text):
    value = 0
    try:
        value = int(float(text))
    except ValueError:
        value = 0
    return value


def clean_flag(text):
    # Turns "1", "1.0", "0", "0.0" into "1" or "0". Anything else becomes "" (invalid)
    answer = ""
    if text in ("1", "1.0"):
        answer = "1"
    elif text in ("0", "0.0"):
        answer = "0"
    return answer


def ratio(top, bottom):
    answer = ""
    if bottom > 0:
        answer = round(top / bottom, 4)
    return answer


def parse_date(text):
    result = None
    for form in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        if result is None:
            try:
                result = datetime.strptime(text, form)
            except ValueError:
                result = None
    return result


def matches(value, wanted):
    # wanted is "all", a comma separated list ("WLDs,LCK"), or for years a range ("2020-2026")
    found = wanted == "all"
    for part in wanted.split(","):
        part = part.strip()
        pieces = part.split("-")
        if part == value:
            found = True
        elif len(pieces) == 2 and pieces[0].isdigit() and pieces[1].isdigit() and value.isdigit():
            if int(pieces[0]) <= int(value) <= int(pieces[1]):
                found = True
    return found


def add_reason(reasons, code):
    if code not in reasons:
        reasons.append(code)


def read_rows(paths, league, year):
    # Keeps only the needed columns. A file with a missing required column is skipped and reported
    wanted = get_required_columns() + get_optional_columns()
    required = get_required_columns()
    rows = []
    problems = []
    skipped = []
    raw_count = 0
    for path in paths:
        with open(path, newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            header = reader.fieldnames or []
            missing = []
            for name in required:
                if name not in header:
                    missing.append(name)
            if len(missing) > 0:
                skipped.append(path)
                problems.append("%s skipped, missing required columns: %s" % (path, ", ".join(missing)))
            else:
                for raw in reader:
                    raw_count += 1
                    league_ok = matches((raw.get("league") or "").strip(), league)
                    year_ok = matches((raw.get("year") or "").strip(), year)
                    if league_ok and year_ok:
                        row = {}
                        for key in wanted:
                            row[key] = (raw.get(key) or "").strip()
                        rows.append(row)
    return rows, raw_count, problems, skipped


def group_games(rows):
    # Oracle's Elixir has 12 rows per game (10 player rows + 2 team rows) but this is checked, not assumed
    games = {}
    rows_without_id = 0
    for row in rows:
        gid = row["gameid"]
        if gid == "":
            rows_without_id += 1
        else:
            if gid not in games:
                games[gid] = {"gameid": gid, "team_rows": [], "player_rows": []}
            if row["position"] == "team":
                games[gid]["team_rows"].append(row)
            else:
                games[gid]["player_rows"].append(row)
    return games, rows_without_id


def team_key(row):
    key = row["teamid"]
    if key == "":
        key = row["teamname"]
    return key


def distinct_values(rows, column):
    values = set()
    for row in rows:
        values.add(row[column])
    return values


def build_meta(game):
    rows = game["team_rows"] + game["player_rows"]
    first = rows[0]
    if len(game["team_rows"]) > 0:
        first = game["team_rows"][0]
    return {"league": first["league"], "year": first["year"], "split": first["split"],
            "playoffs": first["playoffs"], "patch": first["patch"],
            "date_text": first["date"], "date": parse_date(first["date"]),
            "game_no": to_int(first["game"])}


def check_game(game):
    # Fills in the game's details and a list of reason codes. No reasons = valid game
    reasons = []
    all_rows = game["team_rows"] + game["player_rows"]

    teams = {}
    for row in game["team_rows"]:
        if row["side"] not in ("Blue", "Red"):
            add_reason(reasons, "bad_side_value")
        elif row["side"] in teams:
            add_reason(reasons, "duplicate_team_row")
        else:
            teams[row["side"]] = row
    if len(teams) < 2:
        add_reason(reasons, "missing_team_row")

    players = {"Blue": [], "Red": []}
    for row in game["player_rows"]:
        if row["side"] in players:
            players[row["side"]].append(row)
        else:
            add_reason(reasons, "bad_side_value")

    meta = build_meta(game)
    for column in ("league", "year", "date", "game", "patch"):
        if len(distinct_values(all_rows, column)) > 1:
            add_reason(reasons, "inconsistent_game_info")
    if meta["date"] is None:
        add_reason(reasons, "bad_date")
    if meta["game_no"] < 1:
        add_reason(reasons, "bad_game_number")
    for row in all_rows:
        if row["datacompleteness"].lower() == "partial":
            add_reason(reasons, "partial_data")

    team_keys = {}
    missing_bans = 0
    if len(teams) == 2:
        for side in ("Blue", "Red"):
            team_keys[side] = team_key(teams[side])
            if teams[side]["teamname"] == "" or team_keys[side] == "":
                add_reason(reasons, "missing_team_name")
            for n in range(1, 6):
                if teams[side]["ban%d" % n] == "":
                    missing_bans += 1
        if team_keys["Blue"] == team_keys["Red"]:
            add_reason(reasons, "same_team_both_sides")

    champions = []
    for side in ("Blue", "Red"):
        positions = []
        for player in players[side]:
            positions.append(player["position"])
            if player["champion"] == "":
                add_reason(reasons, "missing_player_champion")
            else:
                champions.append(player["champion"])
        if sorted(positions) != ["bot", "jng", "mid", "sup", "top"]:
            add_reason(reasons, "bad_roster")
        if len(set(positions)) < len(positions):
            add_reason(reasons, "duplicate_player_row")
    if len(champions) != len(set(champions)):
        add_reason(reasons, "duplicate_champion_in_game")

    if len(teams) == 2:
        results = {}
        first_flags = {}
        for side in ("Blue", "Red"):
            picks = []
            for n in range(1, 6):
                picks.append(teams[side]["pick%d" % n])
            if "" in picks or len(set(picks)) != 5:
                add_reason(reasons, "missing_pick_order")
            else:
                player_champions = set()
                for player in players[side]:
                    player_champions.add(player["champion"])
                if set(picks) != player_champions:
                    add_reason(reasons, "picks_do_not_match_players")
            results[side] = clean_flag(teams[side]["result"])
            first_flags[side] = clean_flag(teams[side]["firstPick"])
        if results["Blue"] == "" or results["Red"] == "" or results["Blue"] == results["Red"]:
            add_reason(reasons, "bad_result")
        else:
            for side in ("Blue", "Red"):
                for player in players[side]:
                    if clean_flag(player["result"]) != results[side]:
                        add_reason(reasons, "result_mismatch")
        if first_flags["Blue"] == "" or first_flags["Red"] == "" or first_flags["Blue"] == first_flags["Red"]:
            add_reason(reasons, "bad_first_pick")

    placeable = (len(teams) == 2 and len(team_keys) == 2 and "" not in team_keys.values()
                 and team_keys["Blue"] != team_keys["Red"] and meta["date"] is not None
                 and meta["game_no"] >= 1)

    game["teams"] = teams
    game["players"] = players
    game["meta"] = meta
    game["team_keys"] = team_keys
    game["reasons"] = reasons
    game["valid"] = len(reasons) == 0
    game["placeable"] = placeable
    game["missing_bans"] = missing_bans
    game["champions"] = champions
    game["series_id"] = ""
    game["series_status"] = "unplaced"
    game["split_group"] = game["gameid"]
    game["draft_format"] = "not_fearless"
    game["locks_complete"] = True
    game["locks"] = {"Blue": [], "Red": []}


def build_series(games, max_gap_hours):
    # Games are grouped by league, year, split, playoffs flag and team pair, sorted by time.
    # A new series starts when the game number does not go up or the gap is too long.
    # split_group is a stricter grouping (time gap only) meant for train/validation/test splitting
    groups = defaultdict(list)
    for game in games.values():
        if game["placeable"]:
            meta = game["meta"]
            pair = sorted([game["team_keys"]["Blue"], game["team_keys"]["Red"]])
            key = (meta["league"], meta["year"], meta["split"], meta["playoffs"], pair[0], pair[1])
            groups[key].append(game)

    series_list = []
    for key in sorted(groups.keys()):
        members = sorted(groups[key], key=lambda g: (g["meta"]["date"], g["meta"]["game_no"], g["gameid"]))
        current = []
        previous = None
        cluster = ""
        for game in members:
            start_new = False
            gap = 0.0
            if previous is not None:
                gap = (game["meta"]["date"] - previous["meta"]["date"]).total_seconds() / 3600.0
                if game["meta"]["game_no"] <= previous["meta"]["game_no"] or gap > max_gap_hours:
                    start_new = True
            if previous is None or gap > max_gap_hours:
                cluster = game["gameid"]
            game["split_group"] = cluster
            if start_new:
                series_list.append(current)
                current = []
            current.append(game)
            previous = game
        if len(current) > 0:
            series_list.append(current)
    return series_list


def classify_series(members):
    numbers = []
    for game in members:
        numbers.append(game["meta"]["game_no"])
    status = "consistent"
    if numbers[0] != 1:
        status = "uncertain_starts_after_game_1"
    elif numbers != list(range(1, len(numbers) + 1)):
        status = "uncertain_numbering_gap"
    elif len(numbers) > 5:
        status = "uncertain_too_many_games"
    return status


def fearless_format(game, start_date, leagues):
    # Fearless is decided by rule (date and league), not guessed from the picks
    answer = "not_fearless"
    date = game["meta"]["date"]
    if date is not None and date >= start_date:
        if leagues == "all" or game["meta"]["league"] in leagues.split(","):
            answer = "fearless"
    return answer


def has_repeats(games):
    total = 0
    seen = set()
    for game in games:
        total += len(game["champions"])
        seen.update(game["champions"])
    return total != len(seen)


def check_fearless_labels(series_list):
    # Console sanity check only (not written to any file). Compares the rule-based label
    # with champion repeats, so a wrong --fearless-start or --fearless-leagues shows up
    fearless_checked = 0
    fearless_with_repeats = 0
    standard_without_repeats = 0
    for members in series_list:
        fearless_valid = []
        standard_valid = []
        for game in members:
            if game["valid"]:
                if game["draft_format"] == "fearless":
                    fearless_valid.append(game)
                else:
                    standard_valid.append(game)
        if len(fearless_valid) >= 2:
            fearless_checked += 1
            if has_repeats(fearless_valid):
                fearless_with_repeats += 1
        if len(standard_valid) >= 3 and not has_repeats(standard_valid):
            standard_without_repeats += 1
    return fearless_checked, fearless_with_repeats, standard_without_repeats


def attach_series(series_list):
    consistent = 0
    for members in series_list:
        status = classify_series(members)
        if status == "consistent":
            consistent += 1
        for game in members:
            game["series_id"] = members[0]["gameid"]
            game["series_status"] = status
    return consistent


def compute_locks(series_list, scope):
    # Locks use only earlier games of the same series, never the current game.
    # scope "both": locked for both teams. scope "team": locked only for the team that picked it.
    # locks_complete is False when the series is uncertain or an earlier game was invalid
    for members in series_list:
        picked_all = set()
        picked_team = defaultdict(set)
        history_ok = True
        for game in members:
            if game["draft_format"] == "fearless":
                if game["series_status"] == "consistent" and history_ok:
                    if scope == "both":
                        shared = sorted(picked_all)
                        game["locks"] = {"Blue": shared, "Red": list(shared)}
                    else:
                        game["locks"] = {"Blue": sorted(picked_team[game["team_keys"]["Blue"]]),
                                         "Red": sorted(picked_team[game["team_keys"]["Red"]])}
                else:
                    game["locks_complete"] = False
            if game["valid"]:
                for side in ("Blue", "Red"):
                    for player in game["players"][side]:
                        picked_all.add(player["champion"])
                        picked_team[game["team_keys"][side]].add(player["champion"])
            else:
                history_ok = False


def select_games(games, fearless_only):
    # Every valid game is kept (series uncertainty is metadata, not a reason to drop a game)
    valid_games = []
    excluded = []
    for gid in sorted(games.keys()):
        game = games[gid]
        if not game["valid"]:
            excluded.append((gid, "all_outputs", game["reasons"], game["meta"]))
        elif fearless_only and game["draft_format"] != "fearless":
            excluded.append((gid, "all_outputs", ["not_fearless_format"], game["meta"]))
        else:
            valid_games.append(game)
    valid_games.sort(key=lambda g: (g["meta"]["date_text"], g["gameid"]))
    return valid_games, excluded


def build_records(valid_games, pick_info):
    records = []
    for game in valid_games:
        for side, other_side in (("Blue", "Red"), ("Red", "Blue")):
            team_row = game["teams"][side]
            other_row = game["teams"][other_side]
            is_first = clean_flag(team_row["firstPick"]) == "1"
            roles = {}
            for player in game["players"][side]:
                roles[player["champion"]] = player["position"]
            picks = []
            bans = []
            for n in range(1, 6):
                picks.append(team_row["pick%d" % n])
                bans.append(team_row["ban%d" % n])
            records.append({
                "gameid": game["gameid"],
                "league": game["meta"]["league"],
                "year": game["meta"]["year"],
                "split": game["meta"]["split"],
                "playoffs": game["meta"]["playoffs"],
                "series_id": game["series_id"],
                "series_status": game["series_status"],
                "draft_format": game["draft_format"],
                "locks_complete": 1 if game["locks_complete"] else 0,
                "game_in_series": game["meta"]["game_no"],
                "date": game["meta"]["date_text"],
                "patch": game["meta"]["patch"],
                "team": team_row["teamname"],
                "opponent": other_row["teamname"],
                "side": side,
                "first_pick": 1 if is_first else 0,
                "result": clean_flag(team_row["result"]),
                "bans": bans,
                "picks": picks,
                "pick_info": [pick_info[(is_first, n)] for n in range(1, 6)],
                "roles": roles,
                "locked": game["locks"][side],
            })
    return records


def write_drafts(path, records):
    header = ["gameid", "league", "year", "split", "playoffs", "series_id", "series_status",
              "draft_format", "locks_complete", "game_in_series", "date", "patch", "team",
              "opponent", "side", "first_pick", "result"]
    for n in range(1, 6):
        header.append("ban%d" % n)
    for n in range(1, 6):
        header.append("pick%d" % n)
        header.append("pick%d_role" % n)
        header.append("pick%d_overall" % n)
        header.append("pick%d_enemy_seen" % n)
    header.append("locked_champions")

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for r in records:
            line = [r["gameid"], r["league"], r["year"], r["split"], r["playoffs"],
                    r["series_id"], r["series_status"], r["draft_format"],
                    r["locks_complete"], r["game_in_series"], r["date"], r["patch"],
                    r["team"], r["opponent"], r["side"], r["first_pick"], r["result"]]
            line.extend(r["bans"])
            for index in range(5):
                champ = r["picks"][index]
                line.append(champ)
                line.append(r["roles"].get(champ, ""))
                line.append(r["pick_info"][index][0])
                line.append(r["pick_info"][index][1])
            line.append("|".join(r["locked"]))
            writer.writerow(line)
    return len(records)


def write_game_features(path, feature_games):
    header = ["gameid", "series_id", "split_group", "game_in_series", "date", "league", "year",
              "split", "patch", "blue_team", "red_team", "blue_first_pick"]
    for prefix in ("blue", "red"):
        for n in range(1, 6):
            header.append("%s_pick%d" % (prefix, n))
    for prefix in ("blue", "red"):
        for n in range(1, 6):
            header.append("%s_ban%d" % (prefix, n))
    header.append("blue_win")
    header.extend(["series_status", "draft_format"])
    for prefix in ("blue", "red"):
        for role in get_roles():
            header.append("%s_%s" % (prefix, role))

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for game in feature_games:
            blue = game["teams"]["Blue"]
            red = game["teams"]["Red"]
            meta = game["meta"]
            line = [game["gameid"], game["series_id"], game["split_group"], meta["game_no"],
                    meta["date_text"], meta["league"], meta["year"], meta["split"], meta["patch"],
                    blue["teamname"], red["teamname"],
                    1 if clean_flag(blue["firstPick"]) == "1" else 0]
            for row in (blue, red):
                for n in range(1, 6):
                    line.append(row["pick%d" % n])
            for row in (blue, red):
                for n in range(1, 6):
                    line.append(row["ban%d" % n])
            line.append(1 if clean_flag(blue["result"]) == "1" else 0)
            line.extend([game["series_status"], game["draft_format"]])
            for side in ("Blue", "Red"):
                by_role = {}
                for player in game["players"][side]:
                    by_role[player["position"]] = player["champion"]
                for role in get_roles():
                    line.append(by_role.get(role, ""))
            writer.writerow(line)
    return len(feature_games)


def write_excluded(path, excluded):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["gameid", "excluded_from", "reasons", "league", "year", "date", "game"])
        for gid, stage, reasons, meta in excluded:
            writer.writerow([gid, stage, "|".join(reasons), meta["league"], meta["year"],
                             meta["date_text"], meta["game_no"]])
    return len(excluded)


def new_stat():
    return {"picks": 0, "ban_games": set(), "phase1_bans": 0, "present_games": set(),
            "locked_team_games": 0, "wins": 0, "decided": 0, "overall_sum": 0,
            "early": 0, "roles": defaultdict(int)}


def build_champion_stats(records, threshold):
    stats = defaultdict(new_stat)
    for r in records:
        for index in range(5):
            ban = r["bans"][index]
            if ban != "":
                stats[ban]["ban_games"].add(r["gameid"])
                stats[ban]["present_games"].add(r["gameid"])
                if index < 3:
                    stats[ban]["phase1_bans"] += 1
            champ = r["picks"][index]
            stat = stats[champ]
            overall, seen = r["pick_info"][index]
            stat["picks"] += 1
            stat["present_games"].add(r["gameid"])
            stat["overall_sum"] += overall
            if seen <= threshold:
                stat["early"] += 1
            if r["result"] != "":
                stat["decided"] += 1
                if r["result"] == "1":
                    stat["wins"] += 1
            role = r["roles"].get(champ, "")
            if role != "":
                stat["roles"][role] += 1
        for champ in r["locked"]:
            stats[champ]["locked_team_games"] += 1
    return stats


def write_champion_stats(path, records, stats):
    total_games = len(set(r["gameid"] for r in records))
    team_games = 2 * total_games
    header = ["champion", "picks", "bans", "phase1_bans", "pick_rate", "ban_rate", "presence",
              "team_games_locked", "pick_rate_when_available", "wins", "decided", "win_rate",
              "avg_pick_overall", "early_draft_slot_rate", "main_role", "role_counts"]
    names = sorted(stats.keys(), key=lambda name: (-(stats[name]["picks"] + len(stats[name]["ban_games"])), name))
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for name in names:
            s = stats[name]
            main_role = ""
            if len(s["roles"]) > 0:
                main_role = max(sorted(s["roles"]), key=s["roles"].get)
            role_text = ";".join("%s:%d" % (role, s["roles"][role]) for role in sorted(s["roles"]))
            writer.writerow([
                name, s["picks"], len(s["ban_games"]), s["phase1_bans"],
                ratio(s["picks"], total_games), ratio(len(s["ban_games"]), total_games),
                ratio(len(s["present_games"]), total_games), s["locked_team_games"],
                ratio(s["picks"], team_games - s["locked_team_games"]),
                s["wins"], s["decided"], ratio(s["wins"], s["decided"]),
                ratio(s["overall_sum"], s["picks"]), ratio(s["early"], s["picks"]),
                main_role, role_text])
    return len(names)


def build_matchups(valid_games):
    table = defaultdict(lambda: [0, 0])
    for game in valid_games:
        by_slot = {}
        for side in ("Blue", "Red"):
            for player in game["players"][side]:
                by_slot[(side, player["position"])] = player["champion"]
        blue_won = clean_flag(game["teams"]["Blue"]["result"]) == "1"
        for role in get_roles():
            blue = by_slot[("Blue", role)]
            red = by_slot[("Red", role)]
            table[(role, blue, red)][0] += 1
            table[(role, red, blue)][0] += 1
            if blue_won:
                table[(role, blue, red)][1] += 1
            else:
                table[(role, red, blue)][1] += 1
    return table


def write_matchups(path, table):
    keys = sorted(table.keys(), key=lambda key: (key[0], key[1], -table[key][0], key[2]))
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["role", "champion", "opponent", "games", "wins", "win_rate"])
        for key in keys:
            games_played, wins = table[key]
            writer.writerow([key[0], key[1], key[2], games_played, wins,
                             ratio(wins, games_played)])
    return len(keys)


def find_name_variants(stats):
    # Champion names that differ only by case, spaces or punctuation
    groups = defaultdict(set)
    for name in stats.keys():
        simple = "".join(ch for ch in name.lower() if ch.isalnum())
        groups[simple].add(name)
    variants = []
    for simple in sorted(groups.keys()):
        if len(groups[simple]) > 1:
            variants.append(sorted(groups[simple]))
    return variants


def check_written_files(out_dir):
    # Reads the written files back and looks for duplicate or missing records
    problems = []
    ids = []
    with open(os.path.join(out_dir, "game_features.csv"), newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            ids.append(row["gameid"])
            if row["blue_win"] not in ("0", "1"):
                problems.append("game_features.csv: invalid blue_win for " + row["gameid"])
            for side in ("blue", "red"):
                for role in get_roles():
                    if row["%s_%s" % (side, role)] == "":
                        problems.append("game_features.csv: blank %s_%s for %s" % (side, role, row["gameid"]))
    if len(ids) != len(set(ids)):
        problems.append("game_features.csv: duplicate gameid")
    keys = []
    with open(os.path.join(out_dir, "drafts.csv"), newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            keys.append((row["gameid"], row["side"]))
    if len(keys) != len(set(keys)):
        problems.append("drafts.csv: duplicate (gameid, side)")
    if len(keys) != 2 * len(ids):
        problems.append("drafts.csv does not have exactly 2 rows per game_features.csv row")
    return problems


def run_extraction(args, rows, raw_count, skipped, start_date):
    games, rows_without_id = group_games(rows)
    for game in games.values():
        check_game(game)
        game["draft_format"] = fearless_format(game, start_date, args.fearless_leagues)
    series_list = build_series(games, args.max_series_gap_hours)
    consistent = attach_series(series_list)
    compute_locks(series_list, args.fearless_scope)
    valid_games, excluded = select_games(games, args.fearless_only)
    records = build_records(valid_games, get_pick_info())
    stats = build_champion_stats(records, args.blind_threshold)

    os.makedirs(args.out, exist_ok=True)
    written = {}
    written["game_features.csv"] = write_game_features(os.path.join(args.out, "game_features.csv"), valid_games)
    written["drafts.csv"] = write_drafts(os.path.join(args.out, "drafts.csv"), records)
    written["champion_stats.csv"] = write_champion_stats(os.path.join(args.out, "champion_stats.csv"), records, stats)
    written["matchups.csv"] = write_matchups(os.path.join(args.out, "matchups.csv"), build_matchups(valid_games))
    written["excluded_games.csv"] = write_excluded(os.path.join(args.out, "excluded_games.csv"), excluded)
    file_problems = check_written_files(args.out)

    reason_counts = defaultdict(int)
    for gid, stage, reasons, meta in excluded:
        for reason in reasons:
            reason_counts[reason] += 1
    games_missing_bans = 0
    fearless_games = 0
    for game in valid_games:
        if game["missing_bans"] > 0:
            games_missing_bans += 1
        if game["draft_format"] == "fearless":
            fearless_games += 1
    valid_count = 0
    for game in games.values():
        if game["valid"]:
            valid_count += 1
    checked, with_repeats, standard_no_repeats = check_fearless_labels(series_list)

    print("Files skipped (missing required columns): %d" % len(skipped))
    print("Raw rows read (all files, before filters): %d" % raw_count)
    print("Rows kept by --league/--year filters: %d" % len(rows))
    print("Rows without a gameid (ignored): %d" % rows_without_id)
    print("Unique games found: %d" % len(games))
    print("Complete (valid) games: %d" % valid_count)
    print("Games excluded: %d" % (len(games) - len(valid_games)))
    print("Games kept: %d (fearless: %d, not_fearless: %d)" %
          (len(valid_games), fearless_games, len(valid_games) - fearless_games))
    print("Series identified: %d (consistent: %d, uncertain: %d)" %
          (len(series_list), consistent, len(series_list) - consistent))
    print("Valid games with at least one blank ban (left blank): %d" % games_missing_bans)
    if len(reason_counts) > 0:
        print("Exclusion reasons (a game can have several):")
        for reason in sorted(reason_counts.keys()):
            print("  %s: %d" % (reason, reason_counts[reason]))
    print("Fearless label check: %d fearless series with 2+ games, %d of them repeat a champion;"
          % (checked, with_repeats))
    print("  %d not_fearless series with 3+ games show no repeated champion" % standard_no_repeats)
    variants = find_name_variants(stats)
    if len(variants) > 0:
        print("WARNING: champion names that look like the same champion: %s" % variants)
    print("Records written:")
    for name in sorted(written.keys()):
        print("  %s: %d" % (name, written[name]))
    if len(file_problems) > 0:
        print("OUTPUT CHECK FOUND PROBLEMS:")
        for problem in file_problems[:20]:
            print("  " + problem)
    else:
        print("Output check: no duplicate or missing records found")
    print("Files written to: %s/" % args.out)


def main():
    parser = argparse.ArgumentParser(description="Extract draft data from Oracle's Elixir")
    parser.add_argument("csv_paths", nargs="+", help="one or more Oracle's Elixir CSV files")
    parser.add_argument("--league", default="all",
                        help='league codes such as WLDs,LCK, or "all" (default all)')
    parser.add_argument("--year", default="2020-2026",
                        help='years such as 2025,2026 or a range such as 2020-2026, or "all" (default 2020-2026)')
    parser.add_argument("--out", default="output", help="output folder (default output)")
    parser.add_argument("--fearless-scope", choices=["both", "team"], default="both",
                        help="locked for both teams, or only the team that picked it")
    parser.add_argument("--blind-threshold", type=int, default=1,
                        help="a pick counts as early if at most this many enemy picks were already revealed")
    parser.add_argument("--max-series-gap-hours", type=float, default=12.0,
                        help="start a new series if two games of a team pair are further apart than this")
    parser.add_argument("--fearless-start", default="2025-01-01",
                        help="games on or after this date count as fearless (default 2025-01-01)")
    parser.add_argument("--fearless-leagues", default="all",
                        help='leagues that use Fearless from --fearless-start, e.g. LCK,LPL,LEC (default all)')
    parser.add_argument("--fearless-only", action="store_true",
                        help="keep only fearless games in every output (off by default)")
    args = parser.parse_args()

    start_date = parse_date(args.fearless_start)
    rows, raw_count, problems, skipped = read_rows(args.csv_paths, args.league, args.year)
    for problem in problems:
        print("WARNING: " + problem)
    if start_date is None:
        print("ERROR: --fearless-start must look like 2025-01-01. Nothing was written.")
    elif len(skipped) == len(args.csv_paths):
        print("ERROR: no usable input file. Nothing was written.")
    else:
        run_extraction(args, rows, raw_count, skipped, start_date)


if __name__ == "__main__":
    main()
