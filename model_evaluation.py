import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

import config
import data_preprocessing

def get_model_list():
    models = [("Logistic Regression", "lr", config.LR_MODEL_FILE, config.LR_TUNING_FILE),
              ("Random Forest", "rf", config.RF_MODEL_FILE, config.RF_TUNING_FILE)]
    return models


def load_saved_model(path):
    if not path.exists():
        raise FileNotFoundError("Cannot find the saved model " + str(path) + ". Train the model first.")
    return joblib.load(path)


def load_test_data():
    if not config.TEST_FILE.exists():
        raise FileNotFoundError("Cannot find " + str(config.TEST_FILE) + ". Run data_preprocessing.py first.")

    test = pd.read_csv(config.TEST_FILE, keep_default_na=False)
    if config.TARGET not in test.columns:
        raise ValueError("The test set has no " + config.TARGET + " column")
    if test[config.TARGET].nunique() < 2:
        raise ValueError("The test set needs both Blue wins and Red wins")
    return test


def get_predictions(model, preprocessor, test):
    features = preprocessor.transform(test[data_preprocessing.get_input_columns()])
    if list(model.classes_) != [0, 1]:
        raise ValueError("The model classes must be [0, 1] (0 = Red win, 1 = Blue win)")

    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    return predictions, probabilities


def calculate_metrics(y_true, predictions, probabilities):
    metrics = {}
    metrics["accuracy"] = accuracy_score(y_true, predictions)
    metrics["precision"] = precision_score(y_true, predictions, zero_division=0)
    metrics["recall"] = recall_score(y_true, predictions, zero_division=0)
    metrics["f1"] = f1_score(y_true, predictions, zero_division=0)
    metrics["roc_auc"] = roc_auc_score(y_true, probabilities)
    return metrics


def plot_confusion_matrix(matrix, name, path):
    plt.figure(figsize=(4, 3.5))
    labels = ["Red win", "Blue win"]
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(name)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def make_prediction_table(test, predictions, probabilities):
    table = test.copy()
    table["predicted_blue_win"] = predictions
    table["blue_win_probability"] = probabilities.round(4)
    table["correct"] = (table["predicted_blue_win"] == table[config.TARGET]).astype(int)

    # how sure the model was about its answer (0.5 = a coin flip, 1.0 = completely sure)
    confidence = []
    for probability in table["blue_win_probability"]:
        confidence.append(max(probability, 1 - probability))
    table["confidence"] = confidence
    return table


def make_error_summary(table):
    rows = []
    for column in config.ERROR_GROUP_COLUMNS:
        if column in table.columns:
            for value, group in table.groupby(column):
                errors = int((group["correct"] == 0).sum())
                rows.append({"column": column, "value": value, "games": len(group),
                             "errors": errors, "error_rate": round(errors / len(group), 4)})
    return pd.DataFrame(rows)


def get_baseline(metric):
    # the score of always guessing the most common class in the training set
    baseline = 0.5
    if metric != "roc_auc" and config.TRAIN_FILE.exists():
        train = pd.read_csv(config.TRAIN_FILE, keep_default_na=False)
        if metric == "f1":
            blue_share = train[config.TARGET].mean()
            baseline = 2 * blue_share / (1 + blue_share)
        else:
            baseline = train[config.TARGET].value_counts(normalize=True).max()
    return baseline


def check_fit(tuning_file, metric):
    # uses the training and validation scores saved while tuning (never the test scores)
    result = {"train_score": "", "validation_score": "", "train_validation_gap": "", "fit_check": ""}
    train_column = "train_" + metric
    validation_column = "val_" + metric

    if not tuning_file.exists():
        result["fit_check"] = "not checked: " + str(tuning_file.name) + " was not found"
    else:
        tuning = pd.read_csv(tuning_file)
        if train_column not in tuning.columns or validation_column not in tuning.columns:
            result["fit_check"] = ("not checked: " + str(tuning_file.name) + " needs the columns "
                                   + train_column + " and " + validation_column)
        else:
            best = tuning.sort_values(validation_column, ascending=False).iloc[0]
            train_score = float(best[train_column])
            validation_score = float(best[validation_column])
            gap = train_score - validation_score
            baseline = get_baseline(metric)

            if gap > config.OVERFIT_GAP:
                verdict = "possible overfitting (training score is much higher than validation)"
            elif train_score < baseline + config.UNDERFIT_MARGIN and validation_score < baseline + config.UNDERFIT_MARGIN:
                verdict = "possible underfitting (both scores are close to guessing)"
            else:
                verdict = "no large gap and better than guessing"

            result["train_score"] = round(train_score, 4)
            result["validation_score"] = round(validation_score, 4)
            result["train_validation_gap"] = round(gap, 4)
            result["fit_check"] = verdict
    return result


def plot_model_comparison(results, path):
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    chart_data = results.set_index("model")[metric_names]
    chart_data.plot(kind="bar", figsize=(8, 4))
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Test set results")
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def evaluate_model(name, model_type, model_file, tuning_file, test):
    model = load_saved_model(model_file)
    preprocessor = data_preprocessing.load_preprocessor(model_type)
    y_true = test[config.TARGET].values

    predictions, probabilities = get_predictions(model, preprocessor, test)
    print("\nPrediction distribution:", pd.Series(predictions).value_counts().to_dict())
    print("Probability minimum:", probabilities.min())
    print("Probability maximum:", probabilities.max())
    print("Probability quartiles:")
    print(pd.Series(probabilities).quantile([0, 0.25, 0.5, 0.75, 1]))
    metrics = calculate_metrics(y_true, predictions, probabilities)
    matrix = confusion_matrix(y_true, predictions)
    report = classification_report(y_true, predictions, target_names=["Red win", "Blue win"], zero_division=0)

    short_name = name.lower().replace(" ", "_")
    plot_confusion_matrix(matrix, name, config.EVALUATION_DIR / ("confusion_matrix_" + short_name + ".png"))
    with open(config.EVALUATION_DIR / ("classification_report_" + short_name + ".txt"), "w") as file:
        file.write(report)

    # error analysis: the wrong predictions, most confident mistakes first
    table = make_prediction_table(test, predictions, probabilities)
    wrong = table[table["correct"] == 0].sort_values("confidence", ascending=False)
    wrong.to_csv(config.EVALUATION_DIR / ("incorrect_predictions_" + short_name + ".csv"), index=False)
    make_error_summary(table).to_csv(config.EVALUATION_DIR / ("error_summary_" + short_name + ".csv"), index=False)

    fit = check_fit(tuning_file, config.SELECTION_METRIC)

    print("")
    print(name)
    print(report)
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(matrix)
    print("ROC-AUC: " + str(round(metrics["roc_auc"], 4)))
    print("Wrong predictions: " + str(len(wrong)) + " of " + str(len(table)))
    print("Fit check: " + fit["fit_check"])

    row = {"model": name}
    row.update(metrics)
    row.update(fit)
    return row


def main():
    config.make_folders()
    config.check_settings()

    test = load_test_data()
    print("Test set: " + str(len(test)) + " games")

    rows = []
    for name, model_type, model_file, tuning_file in get_model_list():
        rows.append(evaluate_model(name, model_type, model_file, tuning_file, test))

    results = pd.DataFrame(rows)
    results.to_csv(config.EVALUATION_DIR / "evaluation_results.csv", index=False)
    plot_model_comparison(results, config.EVALUATION_DIR / "model_comparison.png")

    best_row = results.sort_values("validation_score", ascending=False).iloc[0]
    print("")
    print("Comparison on the test set:")
    print(results[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]].round(4).to_string(index=False))
    print("Best model by validation " + config.SELECTION_METRIC + ": " + best_row["model"])
    print("Saved the results in " + str(config.EVALUATION_DIR))


if __name__ == "__main__":
    main()
