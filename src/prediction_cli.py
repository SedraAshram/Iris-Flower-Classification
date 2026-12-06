"""Interactive command-line prediction for one Iris flower at a time."""

import math

import pandas as pd

from .data_loader import FEATURE_COLUMNS, TARGET_COLUMN, load_iris_data
from .models import get_models
from .preprocessing import clean_data


def fit_best_model():
    """Fit the selected SVM pipeline on all available labeled Iris records."""
    data, _ = clean_data(load_iris_data())
    model = get_models()["support_vector_machine"]
    model.fit(data[FEATURE_COLUMNS], data[TARGET_COLUMN])
    return model


def read_measurement(prompt, input_fn=input, output_fn=print):
    """Read one positive, plausible measurement in centimeters."""
    while True:
        raw_value = input_fn(prompt).strip()
        if raw_value.lower() == "q":
            return None
        try:
            value = float(raw_value)
        except ValueError:
            output_fn("Please enter a number, or q to quit.")
            continue
        if not math.isfinite(value) or not 0 < value <= 10:
            output_fn("Enter a measurement greater than 0 and no more than 10 cm.")
            continue
        return value


def run_cli(input_fn=input, output_fn=print):
    """Train the selected model once, then accept predictions until quit."""
    output_fn("Iris species predictor")
    output_fn("Enter measurements in centimeters. Type q at any prompt to exit.")
    output_fn("The selected SVM is fitted on all 150 labeled Iris records at startup.")
    model = fit_best_model()

    prompts = [
        ("Sepal length (cm): ", "sepal_length_cm"),
        ("Sepal width (cm): ", "sepal_width_cm"),
        ("Petal length (cm): ", "petal_length_cm"),
        ("Petal width (cm): ", "petal_width_cm"),
    ]
    while True:
        values = {}
        for prompt, column in prompts:
            value = read_measurement(prompt, input_fn, output_fn)
            if value is None:
                output_fn("Goodbye.")
                return
            values[column] = value

        sample = pd.DataFrame([values], columns=FEATURE_COLUMNS)
        prediction = model.predict(sample)[0]
        pretty_species = str(prediction).replace("Iris-", "Iris ").title()
        output_fn(f"Predicted species: {pretty_species}")
        output_fn("")


if __name__ == "__main__":
    run_cli()
