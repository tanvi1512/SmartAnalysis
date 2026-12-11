import os
import re

import numpy as np
import pandas as pd

from flask import (
    Flask, render_template, request, jsonify,
    redirect, url_for, send_file, flash
)

from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from qa_engine import QAEngine


load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "smartanalysis-local-key")

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = "uploads"

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

analyzer = SentimentIntensityAnalyzer()

# Current dataset variables
original_df = None
cleaned_df = None
sentiment_df = None
dataset_filename = None
cleaning_report = {}

# Separate AI Q&A engine (Gemini + FAISS)
qa_engine = QAEngine()


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def display_name(column):
    """Convert internal column name into readable Title Case."""
    return str(column).replace("_", " ").title()


def make_unique_columns(columns):
    """Standardize column names into unique snake_case names."""

    result = []
    seen = {}

    for column in columns:
        name = str(column).strip().lower()
        name = re.sub(r"\s+", "_", name)
        name = re.sub(r"[^a-z0-9_]", "", name)
        name = re.sub(r"_+", "_", name).strip("_")

        if not name:
            name = "column"

        count = seen.get(name, 0)
        seen[name] = count + 1

        if count:
            name = f"{name}_{count + 1}"

        result.append(name)

    return result


def title_case_value(value):
    """Capitalize the first letter of every word in categorical values."""

    if pd.isna(value):
        return value

    if isinstance(value, str):
        return value.strip().title()

    return value


def find_review_column(df):
    """Identify a suitable customer review or feedback column."""

    preferred_columns = [
        "review", "reviews", "feedback", "comment", "comments",
        "description", "text", "message", "opinion",
        "customer_feedback", "review_text"
    ]

    for column in preferred_columns:
        if column in df.columns:
            if (
                df[column].dtype == "object"
                or pd.api.types.is_string_dtype(df[column])
            ):
                return column

    candidates = []

    for column in df.columns:

        if (
            df[column].dtype == "object"
            or pd.api.types.is_string_dtype(df[column])
        ):

            values = df[column].dropna().astype(str)

            if not values.empty:

                average_length = values.str.len().mean()

                if average_length >= 15:
                    candidates.append((column, average_length))

    if candidates:
        candidates.sort(key=lambda item: item[1], reverse=True)
        return candidates[0][0]

    return None


# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

def clean_dataset(df):

    global cleaning_report

    cleaned = df.copy()

    original_rows = len(cleaned)
    original_columns = len(cleaned.columns)

    # Standardize column names
    cleaned.columns = make_unique_columns(cleaned.columns)

    # Identify review column before changing text values
    review_column = find_review_column(cleaned)

    # Remove completely empty rows and columns
    cleaned = cleaned.dropna(how="all")
    cleaned = cleaned.dropna(axis=1, how="all")

    rows_after_empty = len(cleaned)

    # Remove duplicate records
    duplicates_removed = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().copy()

    # Convert blank strings into missing values
    cleaned = cleaned.replace(r"^\s*$", np.nan, regex=True)

    # Trim spaces from text values
    for column in cleaned.select_dtypes(
        include=["object", "string"]
    ).columns:

        cleaned[column] = cleaned[column].apply(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )

    # Convert numeric-looking columns into numeric data
    for column in cleaned.columns:

        if column == review_column:
            continue

        if cleaned[column].dtype == "object":

            converted = pd.to_numeric(
                cleaned[column],
                errors="coerce"
            )

            original_non_missing = cleaned[column].notna().sum()

            if original_non_missing > 0:

                ratio = (
                    converted.notna().sum()
                    / original_non_missing
                )

                if ratio >= 0.85:
                    cleaned[column] = converted

    # Fill missing numerical values using median
    numeric_columns = cleaned.select_dtypes(
        include=np.number
    ).columns

    for column in numeric_columns:

        median_value = cleaned[column].median()

        if pd.notna(median_value):
            cleaned[column] = cleaned[column].fillna(median_value)

    # Fill categorical missing values and apply Title Case
    categorical_columns = cleaned.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in categorical_columns:

        if column == review_column:
            # Preserve original customer review wording
            cleaned[column] = cleaned[column].fillna(
                "No review provided"
            )

        else:
            cleaned[column] = cleaned[column].fillna("Unknown")

            cleaned[column] = cleaned[column].apply(
                title_case_value
            )

    missing_before = int(df.isna().sum().sum())
    missing_after = int(cleaned.isna().sum().sum())

    cleaning_report = {
        "original_rows": original_rows,
        "cleaned_rows": len(cleaned),
        "original_columns": original_columns,
        "cleaned_columns": len(cleaned.columns),
        "empty_rows_removed": original_rows - rows_after_empty,
        "duplicates_removed": duplicates_removed,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "review_column": review_column,

        "columns": [
            {
                "name": column,
                "display_name": display_name(column),
                "dtype": str(cleaned[column].dtype),
                "missing": int(cleaned[column].isna().sum()),
                "unique": int(cleaned[column].nunique(dropna=True))
            }
            for column in cleaned.columns
        ]
    }

    return cleaned


# --------------------------------------------------
# SENTIMENT ANALYSIS
# --------------------------------------------------

def perform_sentiment_analysis(df):

    review_column = find_review_column(df)

    if not review_column:

        return None, {
            "available": False,
            "message": "No suitable review or feedback column found."
        }

    result = df.copy()

    labels = []
    compound_scores = []

    for review in result[review_column].fillna("").astype(str):

        if review.strip().lower() in [
            "", "unknown", "no review provided", "nan", "none"
        ]:

            compound = 0.0
            label = "Neutral"

        else:

            scores = analyzer.polarity_scores(review)
            compound = scores["compound"]

            if compound >= 0.05:
                label = "Positive"

            elif compound <= -0.05:
                label = "Negative"

            else:
                label = "Neutral"

        labels.append(label)
        compound_scores.append(round(compound, 4))

    result["sentiment"] = labels
    result["sentiment_compound"] = compound_scores

    counts = pd.Series(labels).value_counts()
    total = len(labels) or 1

    summary = {
        "available": True,
        "review_column": review_column,
        "total_reviews": len(labels),

        "positive": int(counts.get("Positive", 0)),
        "neutral": int(counts.get("Neutral", 0)),
        "negative": int(counts.get("Negative", 0)),

        "positive_percentage": round(
            counts.get("Positive", 0) / total * 100, 1
        ),

        "neutral_percentage": round(
            counts.get("Neutral", 0) / total * 100, 1
        ),

        "negative_percentage": round(
            counts.get("Negative", 0) / total * 100, 1
        ),

        "average_compound": round(
            result["sentiment_compound"].mean(), 3
        )
    }

    return result, summary


# --------------------------------------------------
# DASHBOARD DATA
# --------------------------------------------------

def build_dashboard_data(df, sentiment_summary):

    numeric_data = []
    categorical_data = []
    review_records = []
    sentiment_group = []

    # Numerical and categorical analysis
    for column in df.columns:

        if pd.api.types.is_numeric_dtype(df[column]):

            series = df[column].dropna()

            if not series.empty:

                numeric_data.append({
                    "name": display_name(column),
                    "column": column,
                    "count": int(series.count()),
                    "mean": round(float(series.mean()), 2),
                    "median": round(float(series.median()), 2),
                    "minimum": round(float(series.min()), 2),
                    "maximum": round(float(series.max()), 2),
                    "values": [
                        float(value)
                        for value in series.head(30).tolist()
                    ]
                })

        else:

            counts = df[column].astype(str).value_counts().head(10)

            categorical_data.append({
                "name": display_name(column),
                "column": column,
                "labels": counts.index.tolist(),
                "values": [
                    int(value) for value in counts.values
                ]
            })

    # Dataset preview
    preview = []

    for _, row in df.head(100).iterrows():

        preview.append({
            display_name(column): (
                str(row[column])
                if pd.notna(row[column])
                else ""
            )
            for column in df.columns
        })

    # Customer review records
    if (
        sentiment_summary.get("available")
        and sentiment_df is not None
    ):

        review_column = sentiment_summary["review_column"]

        for _, row in sentiment_df.head(100).iterrows():

            review_records.append({
                "review": str(row[review_column]),
                "sentiment": str(row["sentiment"]),
                "compound": float(row["sentiment_compound"])
            })

        # Product/category-wise sentiment
        possible_groups = [
            "product", "product_name", "category",
            "item", "brand", "service", "department"
        ]

        group_column = next(
            (
                column for column in possible_groups
                if column in sentiment_df.columns
            ),
            None
        )

        if group_column:

            grouped = sentiment_df.groupby(
                group_column
            )["sentiment"].value_counts().unstack(
                fill_value=0
            )

            for group_name, values in grouped.head(12).iterrows():

                sentiment_group.append({
                    "name": str(group_name),
                    "positive": int(values.get("Positive", 0)),
                    "neutral": int(values.get("Neutral", 0)),
                    "negative": int(values.get("Negative", 0))
                })

    return {
        "numeric": numeric_data,
        "categorical": categorical_data,
        "preview": preview,
        "columns": [
            {
                "name": column,
                "display_name": display_name(column),
                "dtype": str(df[column].dtype)
            }
            for column in df.columns
        ],
        "sentiment_group": sentiment_group,
        "sentiment_summary": sentiment_summary,
        "review_records": review_records
    }


# --------------------------------------------------
# ROUTES
# --------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():

    global original_df
    global cleaned_df
    global sentiment_df
    global dataset_filename

    file = request.files.get("file")

    if not file or not file.filename:

        return jsonify({
            "success": False,
            "message": "Please select a CSV file."
        }), 400

    if not file.filename.lower().endswith(".csv"):

        return jsonify({
            "success": False,
            "message": "Only CSV files are supported."
        }), 400

    try:

        uploaded_df = pd.read_csv(file)

        if uploaded_df.empty:

            return jsonify({
                "success": False,
                "message": "The uploaded CSV is empty."
            }), 400

        # Process dataset
        original_df = uploaded_df.copy()
        dataset_filename = file.filename

        cleaned_df = clean_dataset(original_df)

        sentiment_df, sentiment_summary = (
            perform_sentiment_analysis(cleaned_df)
        )

        if sentiment_df is None:
            sentiment_df = cleaned_df.copy()

        # Build/update the review vector index in the separate Q&A module.
        current_rag_status = qa_engine.build_index(
            cleaned_df,
            find_review_column(cleaned_df)
        )

        dashboard_data = build_dashboard_data(
            cleaned_df,
            sentiment_summary
        )

        return jsonify({
            "success": True,
            "message": "Dataset uploaded and analyzed successfully.",
            "filename": dataset_filename,
            "dashboard": dashboard_data,
            "cleaning": cleaning_report,
            "rag": current_rag_status
        })

    except Exception as error:

        app.logger.exception("Dataset processing failed")

        return jsonify({
            "success": False,
            "message": f"Could not process CSV: {str(error)}"
        }), 500


@app.route("/ask", methods=["POST"])
def ask():
    """Answer numerical and customer-feedback questions about the uploaded CSV."""
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()

    if not question:
        return jsonify({
            "success": False,
            "answer": "Please enter a question."
        }), 400

    if len(question) > 1000:
        return jsonify({
            "success": False,
            "answer": "Please keep your question under 1,000 characters."
        }), 400

    if cleaned_df is None:
        return jsonify({
            "success": False,
            "answer": "Please upload a CSV dataset first."
        }), 400

    try:
        result = qa_engine.answer_question(question, cleaned_df)
        status_code = 200 if result.get("success") else 400
        return jsonify(result), status_code
    except Exception:
        app.logger.exception("Question answering failed")
        return jsonify({
            "success": False,
            "answer": "I couldn't answer that question. Please try again."
        }), 500


@app.route("/rag-status")
def rag_status_route():
    return jsonify(qa_engine.status)


@app.route("/csv-details")
def csv_details():

    if original_df is None or cleaned_df is None:

        flash(
            "Please upload a CSV dataset first.",
            "warning"
        )

        return redirect(url_for("index"))

    original_preview = original_df.head(50).to_html(
        classes="data-table",
        index=False,
        border=0,
        escape=True
    )

    cleaned_preview = cleaned_df.head(50).to_html(
        classes="data-table",
        index=False,
        border=0,
        escape=True
    )

    return render_template(
        "csv_details.html",
        filename=dataset_filename,
        report=cleaning_report,
        original_preview=original_preview,
        cleaned_preview=cleaned_preview
    )


@app.route("/download-cleaned")
def download_cleaned():

    if cleaned_df is None:

        flash("Please upload a dataset first.", "warning")
        return redirect(url_for("index"))

    output_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        "cleaned_dataset.csv"
    )

    cleaned_df.to_csv(output_path, index=False)

    return send_file(
        output_path,
        as_attachment=True,
        download_name="SmartAnalysis_Cleaned_Dataset.csv"
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True)