import json

import config
from draft_predictor import DraftPredictor, PredictorError, MODELS, BANS_PER_SIDE
from fearless_draft import FearlessSeries

SERIES_PATH = config.SAVES_DIR / "series_state.json"


def save_series(series):
    if series is not None:
        SERIES_PATH.parent.mkdir(parents=True, exist_ok=True)
        SERIES_PATH.write_text(json.dumps(series.to_dict(), indent=2))


def load_series():
    series = None
    if SERIES_PATH.exists():
        try:
            series = FearlessSeries.from_dict(json.loads(SERIES_PATH.read_text()))
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            print("Saved series is unreadable (" + str(e) + ").")
    return series


def load_predictors():
    predictors = {}
    for key in MODELS:
        try:
            predictors[key] = DraftPredictor(key)
        except PredictorError as e:
            print("Skipping " + MODELS[key]["name"] + ": " + str(e))
    return predictors


def run_models(draft, predictors):
    results = {}
    for key, p in predictors.items():
        try:
            results[key] = p.predict(draft["blue"], draft["red"], draft["blue_bans"],
                                     draft["red_bans"], draft["unavailable"], draft["blue_first"])
        except PredictorError as e:
            print("\n[" + p.model_name + "] " + str(e))
    return results


def ask(prompt, default=None):
    suffix = " [" + default + "]" if default else ""
    value = input(prompt + suffix + ": ").strip()
    return value or default


def ask_int(prompt, default):
    try:
        number = int(ask(prompt, str(default)))
    except ValueError:
        number = default
    return number


def describe(series):
    wins = series.wins()
    score = "  ".join(team + ": " + str(n) for team, n in wins.items())
    return ("Series " + series.series_id + " | " + series.teams[0] + " vs " + series.teams[1] +
            " | Bo" + str(series.best_of) + " | scope=" + series.scope + " | " + score +
            " | games played=" + str(len(series.games)))


def pick_champion(namer, label, taken, banned, unavailable):
    chosen = None
    while chosen is None:
        raw = ask("  " + label)
        champ = None
        if raw:
            champ = namer.normalize(raw)
            if champ is None:
                hints = namer.suggest(raw)
                if hints:
                    print("    Did you mean: " + ", ".join(hints) + "?")
                keep = ask("    '" + raw + "' was never seen in training. Use it anyway? (y/n)", "n")
                if keep.lower() == "y":
                    champ = raw

        if champ is not None:
            if champ in taken:
                print("    Rejected: " + champ + " is already picked in this draft.")
            elif champ in banned:
                print("    Rejected: " + champ + " is banned.")
            elif champ in unavailable:
                print("    Rejected: " + champ + " was already picked earlier in the series (Fearless).")
            else:
                chosen = champ
    return chosen


def ask_bans(namer, side_label):
    raw = ask(side_label + " bans in order, comma-separated (blank for none)", "") or ""
    bans = []
    for name in filter(None, (x.strip() for x in raw.split(","))):
        champ = namer.normalize(name)
        if champ is None:
            print("  Ignoring '" + name + "' (never seen in training).")
        elif champ in bans:
            print("  Ignoring duplicate ban " + champ + ".")
        else:
            bans.append(champ)
    if len(bans) > BANS_PER_SIDE:
        print("  Only the first " + str(BANS_PER_SIDE) + " bans are used.")
        bans = bans[:BANS_PER_SIDE]
    return bans


def start_series():
    a = ask("Team A name", "Team A")
    b = ask("Team B name", "Team B")
    best_of = ask_int("Best of (3 or 5)", 5)
    scope = ask("Fearless scope: both (either team's pick locks it) or team (own picks only)",
                config.FEARLESS_SCOPE).lower()
    if scope not in ("both", "team"):
        print("Unknown scope, using '" + config.FEARLESS_SCOPE + "'.")
        scope = config.FEARLESS_SCOPE
    series = FearlessSeries(a, b, scope=scope, best_of=best_of)
    save_series(series)
    print("\n" + describe(series))
    return series


def series_problem(series):
    if series is None:
        problem = "No active series. Start or continue one first."
    elif series.is_over():
        problem = "This series is already over. Start a new one."
    else:
        problem = None
    return problem


def build_draft(series, predictors, blue_team, red_team):
    namer = next(iter(predictors.values())) 
    blue_first = ask("Does Blue have first pick? (y/n)", "y").lower() == "y"

    blue_bans = ask_bans(namer, "Blue")
    red_bans = ask_bans(namer, "Red")
    banned = DraftPredictor.banned_set(blue_bans, red_bans)

    unavailable = {"blue": series.unavailable_for(blue_team),
                   "red": series.unavailable_for(red_team)}
    if unavailable["blue"] or unavailable["red"]:
        print("\nLocked for " + blue_team + ": " + str(sorted(unavailable["blue"]) or "none"))
        print("Locked for " + red_team + ": " + str(sorted(unavailable["red"]) or "none"))

    taken, blue, red = set(), {}, {}
    for side, team, name in (("blue", blue, blue_team), ("red", red, red_team)):
        print("\n" + side.title() + " side (" + name + "):")
        for role in config.ROLES:
            champ = pick_champion(namer, config.ROLE_NAMES[role], taken, banned, unavailable[side])
            team[role] = champ
            taken.add(champ)

    print("\nDraft complete.")
    return {"blue_team": blue_team, "red_team": red_team, "blue": blue, "red": red,
            "blue_bans": blue_bans, "red_bans": red_bans, "unavailable": unavailable,
            "blue_first": blue_first}


def create_draft(series, predictors, title="Draft"):
    draft = None
    problem = series_problem(series)
    if problem:
        print(problem)
    else:
        t1, t2 = series.teams
        print("\n--- " + title + " ---")
        blue_team = ask("Which team is Blue side? (" + t1 + "/" + t2 + ")", t1)
        if blue_team in series.teams:
            red_team = t2 if blue_team == t1 else t1
            draft = build_draft(series, predictors, blue_team, red_team)
        else:
            print("Unknown team.")
    return draft


def view_prediction(draft, predictors):
    results = {}
    if draft is None:
        print("No completed draft yet. Choose 'Create a draft' first.")
    else:
        results = run_models(draft, predictors)
        if results:
            print("\n--- Prediction: " + draft["blue_team"] + " (Blue) vs " + draft["red_team"] + " (Red) ---")
            print("Model".ljust(22) + "Blue win".rjust(10) + "Red win".rjust(10) + "   Winner")
            for r in results.values():
                print(r.model_name.ljust(22) + format(r.blue_win_prob, ".1%").rjust(10) +
                      format(r.red_win_prob, ".1%").rjust(10) + "   " + r.winner)

            if len(results) > 1:
                probs = [r.blue_win_prob for r in results.values()]
                agree = len({r.winner for r in results.values()}) == 1
                print(("Models agree." if agree else "Models DISAGREE on the winner.") +
                      " (Blue probability gap: " + format(max(probs) - min(probs), ".1%") + ")")

            for w in sorted({w for r in results.values() for w in r.warnings}):
                print("  Warning: " + w)
    return results


def print_comparison(a, b, predictors):
    ra, rb = run_models(a, predictors), run_models(b, predictors)
    common = [k for k in predictors if k in ra and k in rb]
    if not common:
        print("Could not score both drafts.")
    else:
        print("\n--- Comparison (Blue side win probability) ---")
        print("Model".ljust(22) + "Draft A".rjust(10) + "Draft B".rjust(10) +
              "Difference".rjust(12) + "   Better for Blue")
        picks = {}
        for k in common:
            pa, pb = ra[k].blue_win_prob, rb[k].blue_win_prob
            picks[k] = "Draft A" if pa > pb else "Draft B" if pb > pa else "Tie"
            print(ra[k].model_name.ljust(22) + format(pa, ".1%").rjust(10) + format(pb, ".1%").rjust(10) +
                  format(pa - pb, "+.1%").rjust(12) + "   " + picks[k])

        if len(common) > 1:
            print("Models agree on the better draft." if len(set(picks.values())) == 1
                  else "Models DISAGREE on which draft is better.")
        for w in sorted({w for r in (*ra.values(), *rb.values()) for w in r.warnings}):
            print("  Warning: " + w)
        print("Note: probabilities are uncalibrated estimates; small differences may be noise.")


def compare_drafts(series, predictors):
    problem = series_problem(series)
    if problem:
        print(problem)
    else:
        print("\nYou will enter two alternative drafts. Both follow the same Fearless restrictions,")
        print("but may reuse each other's champions since they are alternatives, not one game.")
        a = create_draft(series, predictors, "Draft A")
        b = create_draft(series, predictors, "Draft B") if a is not None else None
        if a is not None and b is not None:
            print_comparison(a, b, predictors)


def record_result(series, draft):
    recorded = False
    answer = ask("\nRecord this game now? Winner (blue/red/skip)", "skip").lower()
    if answer in ("blue", "red"):
        winner = draft["blue_team"] if answer == "blue" else draft["red_team"]
        series.record_game(draft["blue_team"], draft["red_team"], draft["blue"], draft["red"],
                           winner, draft["blue_bans"], draft["red_bans"])
        save_series(series)
        recorded = True
        print("Game recorded. " + describe(series))
        if series.is_over():
            print("Series complete.")
    else:
        print("Not recorded. Picks will NOT be locked for the next game.")
    return recorded


def run_menu(predictors):
    series, draft = None, None
    running = True
    while running:
        print("=== Fearless Draft Predictor ===")
        print("1. Start new series")
        print("2. Continue existing series")
        print("3. Create a draft")
        print("4. View prediction")
        print("5. Compare two drafts")
        print("6. Exit")
      
        if series:
            print(describe(series))
        choice = ask("Select an option")

        if choice == "1":
            series, draft = start_series(), None
        elif choice == "2":
            series = load_series()
            draft = None
            print(describe(series) if series else "No saved series found.")
        elif choice == "3":
            new_draft = create_draft(series, predictors)
            if new_draft:
                draft = new_draft
                view_prediction(draft, predictors)
                if record_result(series, draft):
                    draft = None
        elif choice == "4":
            view_prediction(draft, predictors)
        elif choice == "5":
            compare_drafts(series, predictors)
        elif choice == "6":
            save_series(series)
            print("Series saved. Goodbye.")
            running = False
        else:
            print("Please choose 1-6.")


def main():
    config.make_folders()
    predictors = load_predictors()
    if predictors:
        run_menu(predictors)
    else:
        print("No trained models could be loaded. Run the training scripts first.")


if __name__ == "__main__":
    main()
