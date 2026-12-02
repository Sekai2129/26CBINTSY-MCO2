import pandas as pd
import config

from draft_predictor import DraftPredictor

# Retrieves the list of champions from the csv file
df = pd.read_csv(config.CHAMPION_STATS_FILE)
CHAMPION_LIST = df['champion'].tolist()
CHAMPION_ROLES = dict(zip(df['champion'], df['main_role']))

# Lists the reserved team names and draft modes, as well as the pick and ban order
TEAMS = ('blue', 'red')
DRAFT_MODES = ('soft', 'hard')
PICK_ORDER = ['blue', 'red', 'red', 'blue', 'blue', 'red', 'red', 'blue', 'blue', 'red']
BAN_ORDER = ['blue', 'red'] * 5

class Series():
    def __init__(self, model_key):
        self.predictor = DraftPredictor(model_key=model_key)
        self.series_winner = None
        self.draft_mode = None
        self.series_length = None
        self.wins_needed = None
        self.bans_persist = None
        self.allow_skip_ban = None
        self.pick_order = PICK_ORDER.copy()
        self.ban_order = BAN_ORDER.copy()
        self.wins = {'blue': 0, 'red': 0}
        self.series_games = []
        self.locks = {'blue': [], 'red': []}
        self.banned_champions = []
        self.picks = {'blue': {}, 'red': {}}
        self.bans = {'blue': [], 'red': []}

    # Sets up the series by prompting the user for the draft mode and series length, and calculates the number of wins needed to win the series
    def series_setup(self):
        self.draft_mode = input("Enter draft mode (soft/hard): ").lower()
        while self.draft_mode not in DRAFT_MODES:
            self.draft_mode = input("Invalid mode. Enter draft mode (soft/hard): ").lower()

        self.series_length = input("Enter series length (3 or 5): ").strip()
        while self.series_length not in ('3', '5'):
            self.series_length = input("Invalid length. Enter series length (3 or 5): ").strip()
        self.series_length = int(self.series_length)

        self.bans_persist = input("Do bans persist across games? (yes/no): ").lower()
        while self.bans_persist not in ('yes', 'no'):
            self.bans_persist = input("Invalid input. Do bans persist across games? (yes/no): ").lower()

        self.allow_skip_ban = input("Allow skipping bans? (yes/no): ").lower()
        while self.allow_skip_ban not in ('yes', 'no'):
            self.allow_skip_ban = input("Invalid input. Allow skipping bans? (yes/no): ").lower()

        self.wins_needed = (self.series_length // 2) + 1

    def unavailable_champions(self):
        locked_champions = {}
        if self.draft_mode == "hard":
            both_locks = set(self.locks['blue']) | set(self.locks['red'])
            locked_champions.update({'blue': both_locks, 'red': both_locks})
        locked_champions.update({
            'blue': set(self.locks['blue']),
            'red': set(self.locks['red'])
        })
        return locked_champions

    # Checks if the champion is locked for the given team, based on the mode
    def is_locked(self, champion, team):
        locked = False
        if self.draft_mode == "hard":
            if champion in self.locks['blue'] or champion in self.locks['red']:
                locked = True
        else:
            if champion in self.locks[team]:
                locked = True

        return locked

    # Checks if the champion is locked for both teams, regardless of the mode
    def is_locked_for_all(self, champion):
        return self.is_locked(champion, 'blue') and self.is_locked(champion, 'red')

    # Runs the ban phase, allowing teams to ban champions based on the ban order and checking for locks and bans
    def ban_phase(self):
        
        ban_count = 0
        self.bans = {'blue': [], 'red': []}

        while len(self.ban_order) > ban_count:
            team = self.ban_order[ban_count]
            choice = input("Pick a champion to ban (NO_BAN to skip): ")

            if choice == "NO_BAN":
                if self.allow_skip_ban == "no":
                    print("Skipping bans is not allowed.")
                else:
                    print(f"{team} has chosen to skip their ban.")
                    ban_count += 1
            else:
                choice = self.predictor.normalize(choice)
                if choice is None:
                    print("Champion is unknown.")
                elif self.is_locked_for_all(choice):
                    print("Champion is locked in already.")
                elif choice in self.banned_champions:
                    print("Champion is already banned in this game.")
                else:
                    self.banned_champions.append(choice)
                    self.bans[team].append(choice)
                    ban_count += 1

    def choose_role(self, team, champion):
        if champion not in CHAMPION_ROLES:
            print("Champion is unknown.")
            return None

        role = CHAMPION_ROLES[champion]
        if role in self.picks[team]:
            print(f"{team.title()} team already has a champion for the role {role}.")
            return None

        return role

    # Runs the pick phase, allowing teams to pick champions based on the pick order and checking for locks and bans
    def pick_phase(self):
        pick_count = 0

        while len(self.pick_order) > pick_count:
            team = self.pick_order[pick_count]
            choice = self.predictor.normalize(input("Pick a champion to pick: "))

            if choice is None:
                print("Champion is unknown.")
            elif self.is_locked(choice, team):
                if self.draft_mode == "hard":
                    print("Champion is locked in already for both teams.")
                else:
                    print("Champion is locked in already for your team.")
            elif choice in self.banned_champions:
                print("Champion is already banned in this game.")
            elif choice in set(self.picks['blue'].values()) | set(self.picks['red'].values()):
                print("Champion is already picked in this game.")
            else:
                role = self.choose_role(team, choice)
                if role is not None:
                    self.picks[team][role] = choice
                    pick_count += 1

    # Resets the series state, clearing wins, series games, locks, banned champions, available champions, picks, and bans
    def reset_series(self):
        self.wins = {'blue': 0, 'red': 0}
        self.series_games = []
        self.locks = {'blue': [], 'red': []}
        self.banned_champions = []
        self.picks = {'blue': {}, 'red': {}}
        self.bans = {'blue': [], 'red': []}

    # Resets the game state for the next game in the series, clearing picks, bans, and available champions
    def reset_game(self):
        if not self.bans_persist:
            self.banned_champions = []
        self.picks = {'blue': {}, 'red': {}}
        self.bans = {'blue': [], 'red': []}

    def run_series(self):
        while self.wins['blue'] < self.wins_needed and self.wins['red'] < self.wins_needed:

            # Reset the game state for the next game in the series
            self.reset_game()

            # Displays the current game number in the series and runs the ban and pick phases
            print(f"Starting game {len(self.series_games) + 1} of the series.")
            self.ban_phase()
            self.pick_phase()

            # Replace code with prediction model to determine winner, and updates the details for each series
            results = self.predictor.predict(self.picks['blue'], self.picks['red'], 
                                            blue_bans=self.bans['blue'], red_bans=self.bans['red'], 
                                            unavailable=self.unavailable_champions(), blue_first_pick=(self.pick_order[0] == 'blue'))
            self.wins[results.winner.lower()] += 1
            self.series_games.append({
                'game_number': len(self.series_games) + 1,
                'blue_win_prob': results.blue_win_prob,
                'red_win_prob': results.red_win_prob,
                'winner': results.winner,
                'picks': self.picks.copy(),
                'bans': self.bans.copy()
            })

            # Appends all picks to the locks for both teams at the end of the series
            for team in self.picks:
                self.locks[team].extend(self.picks[team].values())

            # Check if series is ongoing
            if self.wins['blue'] < self.wins_needed and self.wins['red'] < self.wins_needed:
                print("Series is still ongoing. Swapping sides for the next game.")
                self.pick_order.reverse()
                self.ban_order.reverse()

        # Declares the winner of the series based on the number of wins for each team
        if self.wins['blue'] >= self.wins_needed:
            self.series_winner = 'blue'
        else:
            self.series_winner = 'red'

        # Displays the results of the games and the series winner
        print(f"The series winner is: {self.series_winner}")
        print("Series games details:")
        for game in self.series_games:
            print(game)