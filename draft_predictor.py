import difflib
from dataclasses import dataclass, field

import joblib
import pandas as pd

import config
from data_preprocessing import get_input_columns, load_preprocessor

MODELS = {
    "lr": {"name": "Logistic Regression", "file": config.LR_MODEL_FILE},
    "rf": {"name": "Random Forest", "file": config.RF_MODEL_FILE},
}
NO_BAN = "NONE"      
BANS_PER_SIDE = 5


class PredictorError(Exception):
    pass


@dataclass
class PredictionResult:
    winner: str                      
    blue_win_prob: float
    red_win_prob: float
    model_key: str
    model_name: str
    warnings: list = field(default_factory=list)


class DraftPredictor:
    def __init__(self, model_key):
        if model_key not in MODELS:
            raise PredictorError("Unknown model '" + model_key + "'. Options: " + ", ".join(MODELS))
        self.model_key = model_key
        self.model_name = MODELS[model_key]["name"]

        path = MODELS[model_key]["file"]
        if not path.exists():
            raise PredictorError("Cannot find " + str(path) + ". Train the model first.")
        self.model = joblib.load(path)
        try:
            self.preprocessor = load_preprocessor(model_key)
        except FileNotFoundError as e:
            raise PredictorError(str(e))

        self._read_encoder_categories()

    def _read_encoder_categories(self):
        try:
            encoder = self.preprocessor.named_transformers_["champions"]
            columns = list(encoder.feature_names_in_)
            self.slot_champions = {c: set(cats) for c, cats in zip(columns, encoder.categories_)}
        except (KeyError, AttributeError):
            raise PredictorError("The saved preprocessor does not have the expected 'champions' encoder.")

        every = set()
        for cats in self.slot_champions.values():
            every |= cats
        every.discard(NO_BAN)
        self._lookup = {c.lower(): c for c in every}

    def known_champions(self):
        return sorted(self._lookup.values())

    def normalize(self, name):
        return self._lookup.get(name.strip().lower())

    def suggest(self, name):
        close = difflib.get_close_matches(name.strip().lower(), list(self._lookup), n=3, cutoff=0.6)
        return [self._lookup[c] for c in close]

    @staticmethod
    def banned_set(blue_bans, red_bans):
        return {b for b in list(blue_bans or []) + list(red_bans or []) if b and b != NO_BAN}

    def validate_draft(self, blue, red, blue_bans=None, red_bans=None, unavailable=None):
        unavailable = unavailable or {"blue": set(), "red": set()}
        banned = self.banned_set(blue_bans, red_bans)
        errors, seen = [], {}

        for side, team in (("blue", blue), ("red", red)):
            for role in config.ROLES:
                label = side.title() + " " + config.ROLE_NAMES[role]
                champ = team.get(role)
                if not champ:
                    errors.append(label + " has no champion.")
                    continue
                if champ in seen:
                    errors.append(champ + " is picked twice (" + seen[champ] + " and " + label + ").")
                seen[champ] = label
                if champ in banned:
                    errors.append(champ + " (" + label + ") is banned this game.")
                if champ in unavailable.get(side, set()):
                    errors.append(champ + " (" + label + ") was already picked earlier in the series (Fearless).")
            extra = set(team) - set(config.ROLES)
            if extra:
                errors.append(side.title() + " has unknown roles: " + str(sorted(extra)) + ".")

        for side, bans in (("Blue", blue_bans), ("Red", red_bans)):
            real = [b for b in (bans or []) if b and b != NO_BAN]
            if len(real) > BANS_PER_SIDE:
                errors.append(side + " has more than " + str(BANS_PER_SIDE) + " bans.")
            if len(set(real)) != len(real):
                errors.append(side + " bans the same champion twice.")
        return errors

    @staticmethod
    def _padded(bans):
        bans = [b for b in (bans or []) if b and b != NO_BAN][:BANS_PER_SIDE]
        return bans + [NO_BAN] * (BANS_PER_SIDE - len(bans))

    def build_row(self, blue, red, blue_bans, red_bans, blue_first_pick):
        row = {}
        for side, team in (("blue", blue), ("red", red)):
            for role in config.ROLES:
                row[side + "_" + role] = team[role]

        if config.USE_BANS:
            for side, bans in (("blue", blue_bans), ("red", red_bans)):
                for number, ban in enumerate(self._padded(bans), start=1):
                    row[side + "_ban" + str(number)] = ban

        available_numbers = {"blue_first_pick": int(bool(blue_first_pick))}
        for column in config.NUMERIC_FEATURES:
            if column not in available_numbers:
                raise PredictorError("Numeric feature '" + column + "' is in config.NUMERIC_FEATURES "
                                     "but the predictor has no way to supply it yet.")
            row[column] = available_numbers[column]

        columns = get_input_columns()
        missing = [c for c in columns if c not in row]
        if missing:
            raise PredictorError("Could not build these input columns: " + ", ".join(missing))
        return pd.DataFrame([row])[columns]

    def slot_warnings(self, blue, red):
        warnings = []
        for side, team in (("blue", blue), ("red", red)):
            for role in config.ROLES:
                champ, column = team[role], side + "_" + role
                label = side.title() + " " + config.ROLE_NAMES[role]
                if champ not in self._lookup.values():
                    warnings.append(champ + " (" + label + ") was never seen in training, "
                                    "so the model has no information about it.")
                elif champ not in self.slot_champions.get(column, set()):
                    warnings.append(champ + " was never played in the " + label +
                                    " slot in training, so that pick adds no information.")
        return warnings

    def predict(self, blue, red, blue_bans=None, red_bans=None, unavailable=None, blue_first_pick=True):
        errors = self.validate_draft(blue, red, blue_bans, red_bans, unavailable)
        if errors:
            raise PredictorError("Invalid draft:\n  - " + "\n  - ".join(errors))

        row = self.build_row(blue, red, blue_bans, red_bans, blue_first_pick)
        X = self.preprocessor.transform(row)
        classes = list(self.model.classes_)
        if 1 not in classes:
            raise PredictorError("The model was not trained with a Blue win class (1).")
        blue_prob = float(self.model.predict_proba(X)[0][classes.index(1)])

        return PredictionResult(
            winner="Blue" if blue_prob >= 0.5 else "Red",
            blue_win_prob=blue_prob,
            red_win_prob=1 - blue_prob,
            model_key=self.model_key,
            model_name=self.model_name,
            warnings=self.slot_warnings(blue, red),
        )
