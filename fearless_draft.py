import pandas as pd

TEAMS = ('blue', 'red')
DRAFT_MODES = ('soft', 'hard')
PICK_ORDER = ['blue', 'red', 'red', 'blue', 'blue', 'red', 'red', 'blue', 'blue', 'red']
BAN_ORDER = ['blue', 'red', 'blue', 'red', 'blue', 'red', 'blue', 'red', 'blue', 'red']

df = pd.read_csv("champion_stats.csv")
champion_list = df['champion'].tolist()

def opponent(side):
    return "red" if side == "blue" else "blue"

class FearlessSeries:
    def __init__(self, champion_pool, best_of=3, scope="hard"):
        if scope not in ("hard", "soft"):
            raise ValueError("scope must be 'hard' or 'soft'")
        if best_of % 2 == 0:
            raise ValueError("best_of must be odd (1, 3, 5, ...)")

        self.champions = list(champion_pool)
        self._lookup = {c.lower(): c for c in self.champions}  
        self.best_of = best_of
        self.wins_needed = best_of // 2 + 1
        self.scope = scope                     
        self.reset_series()

    def reset_series(self):
        self.series = []                               
        self.wins = {"blue": 0, "red": 0}
        self.prev_champions = {"blue": {}, "red": {}}  
        self.game_number = 1
        self.start_game()

    def start_game(self):
        self.blue_team = []
        self.red_team = []
        self.banned_champions = {}   
        self.avail_champions = {s: set(self.champions) for s in TEAMS}

    def is_over(self):
        return max(self.wins.values()) >= self.wins_needed

    def end_game(self, winner):
        if winner not in TEAMS:
            raise ValueError("winner must be 'blue' or 'red'")

        self.series.append({
            "game": self.game_number,
            "winner": winner,
            "blue": list(self.blue_team),
            "red": list(self.red_team),
            "bans": dict(self.banned_champions),
        })

        for side, team in (("blue", self.blue_team), ("red", self.red_team)):
            for champ in team:
                self.prev_champions[side][champ] = self.game_number

        self.wins[winner] += 1

        if not self.is_over():     
            self.game_number += 1
            self.start_game()

def fearless_locked_game(self, champ, side):
    """Game number that locked this champion for `side`, or None."""
    sides = TEAMS if self.scope == "hard" else (side,)
    for s in sides:
        if champ in self.prev_champions[s]:
            return self.prev_champions[s][champ]
    return None

def _validate(self, name, side, for_ban=False):
    """Return (champion, None) if selectable by `side`, else (None, reason)."""
    champ = self._lookup.get(name.strip().lower())
    if champ is None:
        return None, f"'{name}' is not in the champion pool."
    if champ in self.blue_team or champ in self.red_team:
        return None, f"{champ} was already picked this game."

    info = self.banned_champions.get(champ)
    if for_ban and info:
        return None, f"{champ} is already banned this game."
    if champ not in self.avail_champions[side]:
        if info and info["type"] == "soft":
            return None, (f"{champ} is soft-banned by {info['by']} "
                            f"(unavailable to {side}).")
        return None, f"{champ} is hard-banned (unavailable to both teams)."

    locked_in = self.fearless_locked_game(champ, side)
    if locked_in is not None:
        return None, f"{champ} is locked by Fearless (played in game {locked_in})."
    return champ, None

def ban(self, side, name, ban_type="hard"):
    if ban_type not in DRAFT_MODES:
        return False, "Ban type must be 'hard' or 'soft'."
    champ, reason = self._validate(name, side, for_ban=True)
    if champ is None:
        return False, reason                       # REJECT, DISPLAY reason

    self.banned_champions[champ] = {"by": side, "type": ban_type}
    # UPDATE available pools: hard blocks both teams, soft blocks the opponent only
    affected = TEAMS if ban_type == "hard" else (opponent(side),)
    for s in affected:
        self.avail_champions[s].discard(champ)

    if ban_type == "hard":
        return True, f"{side.title()} hard-bans {champ} (blocked for both teams)."
    return True, (f"{side.title()} soft-bans {champ} "
                    f"(blocked for {opponent(side)} only).")

def pick(self, side, name):
    champ, reason = self._validate(name, side)
    if champ is None:
        return False, reason                       # REJECT, DISPLAY reason
    team = self.blue_team if side == "blue" else self.red_team
    team.append(champ)                             # ACCEPT: add to team
    for s in TEAMS:                                # a champion can only be picked once per game
        self.avail_champions[s].discard(champ)
    return True, f"{side.title()} picks {champ}."

def usable_champions(self):
    """Champions not locked for either side (rough pool-size check)."""
    return [c for c in self.champions
            if all(self.fearless_locked_game(c, s) is None for s in TEAMS)]

def ask_pick(series, side):
    """Re-ask the SAME team until the pick is accepted."""
    while True:
        ok, message = series.pick(side, input(f"{side.title()} pick: "))
        print("  " + message)
        if ok:
            return


def ask_ban(series, side):
    """Re-ask the SAME team until the ban is accepted. Returns False if skipped."""
    while True:
        name = input(f"{side.title()} ban (blank to skip the rest): ")
        if not name.strip():
            return False
        ban_type = input("  Ban type (hard/soft) [hard]: ").strip().lower() or "hard"
        ok, message = series.ban(side, name, ban_type)
        print("  " + message)
        if ok:
            return True


def run_cli(best_of=3, scope="hard"):
    series = FearlessSeries(CHAMPION_POOL, best_of=best_of, scope=scope)

    while not series.is_over():                        # WHILE series is ongoing
        print(f"\n=== Game {series.game_number} "
              f"(Blue {series.wins['blue']} - {series.wins['red']} Red) ===")

        if len(series.usable_champions()) < 10:
            print("Not enough unlocked champions left to draft this game.")
            break

        print("-- Ban phase --")
        for side in BAN_ORDER:
            if not ask_ban(series, side):
                break

        print("-- Pick phase --")
        for side in PICK_ORDER:
            ask_pick(series, side)

        print(f"\nBlue: {', '.join(series.blue_team)}")
        print(f"Red:  {', '.join(series.red_team)}")

        winner = ""
        while winner not in SIDES:
            winner = input("Winner (blue/red): ").strip().lower()
        series.end_game(winner)

    print("\n=== Series over ===")
    print(f"Final score: Blue {series.wins['blue']} - {series.wins['red']} Red")
    for g in series.series:
        print(f"  Game {g['game']}: {g['winner']} won")

    series.reset_series()















series_winner = []
series_red_config = []
series_blue_config = []

# series_input = dict(winner = red/blue, red_team =, blue_team =)

avail_champions = []
prev_champions = []
blocked_champions = []

def game_simulation():
    turn = "red"
    while (series_winner.count("red") <= threshold 
        and series_winner.count("blue") <= threshold):
        while series_red_config.count < 5 or series_blue_config < 5:
            if turn == "red":
