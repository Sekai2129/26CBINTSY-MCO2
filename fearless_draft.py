import uuid

class FearlessSeries:
    def __init__(self, team_a, team_b, scope="both", best_of=5):
        if scope not in ("both", "team"):
            raise ValueError("Invalid Fearless scope.")

        if best_of not in (3, 5):
            raise ValueError("Best of must be 3 or 5.")

        self.series_id = str(uuid.uuid4())[:8]
        self.teams = [team_a, team_b]
        self.scope = scope
        self.best_of = best_of
        self.games = []

    @classmethod
    def from_dict(cls, data):
        series = cls(
            data["teams"][0],
            data["teams"][1],
            data["scope"],
            data["best_of"]
        )
        series.series_id = data.get("series_id", series.series_id)
        series.games = data.get("games", [])
        return series

    def to_dict(self):
        return {
            "series_id": self.series_id,
            "teams": self.teams,
            "scope": self.scope,
            "best_of": self.best_of,
            "games": self.games
        }

    def wins(self):
        scores = {team: 0 for team in self.teams}

        for game in self.games:
            winner = game["winner"]
            if winner in scores:
                scores[winner] += 1

        return scores

    def is_over(self):
        needed = (self.best_of // 2) + 1
        return any(score >= needed for score in self.wins().values())

    def unavailable_for(self, team):
        unavailable = set()

        for game in self.games:
            if self.scope == "both":
                unavailable.update(game["blue"].values())
                unavailable.update(game["red"].values())

            elif team == game["blue_team"]:
                unavailable.update(game["blue"].values())

            elif team == game["red_team"]:
                unavailable.update(game["red"].values())

        return unavailable

    def record_game(self, blue_team, red_team, blue, red, winner,
                    blue_bans=None, red_bans=None):
        if self.is_over():
            raise ValueError("This series is already over.")

        if blue_team not in self.teams or red_team not in self.teams:
            raise ValueError("Unknown team.")

        if blue_team == red_team or winner not in (blue_team, red_team):
            raise ValueError("Invalid game result.")

        self.games.append({
            "game_number": len(self.games) + 1,
            "blue_team": blue_team,
            "red_team": red_team,
            "blue": dict(blue),
            "red": dict(red),
            "winner": winner,
            "blue_bans": list(blue_bans or []),
            "red_bans": list(red_bans or [])
        })
