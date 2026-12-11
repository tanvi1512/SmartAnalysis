
"""
SmartAnalysis Q&A Engine
-----------------------
Contains Gemini, embeddings, NumPy vector search,
numerical Q&A and RAG.

The Flask application imports QAEngine and passes it
the cleaned DataFrame.
"""

import os
import re

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


class QAEngine:
    """Manages Gemini and an in-memory NumPy vector index."""

    def __init__(self):
        self.client = None
        self.index = None
        self.documents = []

        self.status = {
            "available": False,
            "indexed_reviews": 0,
            "message": "Upload a CSV dataset to initialize review-based Q&A."
        }

        self.gemini_model = os.getenv(
            "GEMINI_MODEL", "gemini-2.5-flash"
        )

        self.embedding_model = os.getenv(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        )

        self.embedding_dimension = 768
        self.batch_size = 64
        self.max_reviews = 5000

    @property
    def available(self):
        return self.client is not None

    @staticmethod
    def display_name(column):
        return str(column).replace("_", " ").title()

    # --------------------------------------------------
    # GEMINI INITIALIZATION
    # --------------------------------------------------

    def _initialize_gemini(self):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            self.client = None
            return False, "GEMINI_API_KEY is missing from your .env file."

        if genai is None or types is None:
            self.client = None
            return False, (
                "Gemini dependencies are missing. "
                "Install the packages listed in requirements.txt."
            )

        try:
            self.client = genai.Client(api_key=api_key)
            return True, "Gemini client initialized."

        except Exception as error:
            self.client = None
            return False, f"Could not initialize Gemini: {error}"

    # --------------------------------------------------
    # TEXT EMBEDDINGS USING GEMINI
    # --------------------------------------------------

    def _embed(self, texts, task_type):

        if not self.client:
            raise RuntimeError("Gemini is not initialized.")

        response = self.client.models.embed_content(
            model=self.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.embedding_dimension
            )
        )

        vectors = [
            item.values for item in response.embeddings
        ]

        if len(vectors) != len(texts):
            raise RuntimeError(
                "Gemini returned an unexpected embedding count."
            )

        matrix = np.asarray(vectors, dtype="float32")

        # Normalize vectors using NumPy.
        # This allows cosine similarity using dot product.
        norms = np.linalg.norm(
            matrix,
            axis=1,
            keepdims=True
        )

        matrix = matrix / np.maximum(norms, 1e-12)

        return matrix

    # --------------------------------------------------
    # CREATE SEARCHABLE CUSTOMER REVIEW DOCUMENTS
    # --------------------------------------------------

    def _make_document(self, row, review_column):

        review = str(row.get(review_column, "")).strip()

        if not review or review.lower() in {
            "unknown",
            "no review provided",
            "nan",
            "none"
        }:
            return ""

        metadata = []

        for column in row.index:

            if column == review_column or column in {
                "sentiment",
                "sentiment_compound"
            }:
                continue

            value = row.get(column)

            if pd.notna(value):
                metadata.append(
                    f"{self.display_name(column)}: {value}"
                )

        prefix = " | ".join(metadata)

        if prefix:
            return (
                f"{prefix}\n"
                f"Customer review: {review}"
            )

        return review

    # --------------------------------------------------
    # BUILD NUMPY REVIEW VECTOR INDEX
    # --------------------------------------------------

    def build_index(self, dataframe, review_column):
        """
        Build a NumPy vector index after a dataset is uploaded.
        """

        self.index = None
        self.documents = []

        if not review_column:

            self.status = {
                "available": False,
                "indexed_reviews": 0,
                "message": (
                    "No review or feedback column was found. "
                    "Numerical Q&A is still available."
                )
            }

            return self.status

        ok, message = self._initialize_gemini()

        if not ok:

            self.status = {
                "available": False,
                "indexed_reviews": 0,
                "message": (
                    f"{message} Numerical Q&A remains available."
                )
            }

            return self.status

        try:

            documents = []

            # Extract customer reviews
            for _, row in dataframe.head(
                self.max_reviews
            ).iterrows():

                document = self._make_document(
                    row,
                    review_column
                )

                if document:
                    documents.append(document)

            if not documents:

                self.status = {
                    "available": False,
                    "indexed_reviews": 0,
                    "message": (
                        "No usable customer review text was found."
                    )
                }

                return self.status

            # Generate embeddings in batches
            batches = []

            for start in range(
                0,
                len(documents),
                self.batch_size
            ):

                batch = documents[
                    start:start + self.batch_size
                ]

                embeddings = self._embed(
                    batch,
                    "RETRIEVAL_DOCUMENT"
                )

                batches.append(embeddings)

            vectors = np.vstack(batches).astype("float32")

            # Store normalized vectors directly.
            # NumPy will perform similarity search.
            self.index = vectors
            self.documents = documents

            self.status = {
                "available": True,
                "indexed_reviews": len(documents),
                "review_column": review_column,
                "message": (
                    f"RAG ready: {len(documents)} reviews "
                    "indexed using NumPy."
                )
            }

        except Exception as error:

            self.index = None
            self.documents = []

            self.status = {
                "available": False,
                "indexed_reviews": 0,
                "message": (
                    "Could not build the review index. "
                    f"Details: {error}"
                )
            }

        return self.status

    # --------------------------------------------------
    # FIND NUMERICAL COLUMN
    # --------------------------------------------------

    def _find_numeric_column(self, question, dataframe):

        q = question.lower()

        numeric_columns = list(
            dataframe.select_dtypes(
                include=np.number
            ).columns
        )

        synonyms = {
            "rating": [
                "rating", "ratings", "star", "stars", "score"
            ],
            "sales": [
                "sales", "revenue", "income", "turnover"
            ],
            "price": [
                "price", "cost", "amount"
            ],
            "quantity": [
                "quantity", "qty", "units", "volume"
            ],
            "profit": [
                "profit", "margin", "earnings"
            ],
            "age": ["age"],
        }

        for column in numeric_columns:

            terms = {
                str(column).lower(),
                self.display_name(column).lower()
            }

            terms.update(
                synonyms.get(str(column).lower(), [])
            )

            for term in terms:

                if term and re.search(
                    r"\b" + re.escape(term) + r"\b",
                    q
                ):
                    return column

        if len(numeric_columns) == 1:
            return numeric_columns[0]

        return None

    # --------------------------------------------------
    # NUMERICAL QUESTION ANSWERING USING PANDAS
    # --------------------------------------------------

    def _answer_numeric(self, question, dataframe):

        q = question.lower()

        if any(term in q for term in [
            "how many rows",
            "number of rows",
            "total records",
            "total rows"
        ]):

            return (
                f"Your cleaned dataset contains "
                f"{len(dataframe):,} records."
            )

        if any(term in q for term in [
            "how many columns",
            "number of columns",
            "total columns"
        ]):

            return (
                f"Your cleaned dataset contains "
                f"{len(dataframe.columns)} columns."
            )

        column = self._find_numeric_column(
            question,
            dataframe
        )

        if column is None:
            return None

        series = pd.to_numeric(
            dataframe[column],
            errors="coerce"
        ).dropna()

        if series.empty:

            return (
                f"There are no valid numerical values in "
                f"{self.display_name(column)}."
            )

        label = self.display_name(column)

        if any(word in q for word in ["average", "mean"]):

            value, metric = series.mean(), "average"

        elif "median" in q:

            value, metric = series.median(), "median"

        elif any(word in q for word in [
            "highest", "maximum", "max", "most"
        ]):

            value, metric = series.max(), "maximum"

        elif any(word in q for word in [
            "lowest", "minimum", "min", "least"
        ]):

            value, metric = series.min(), "minimum"

        elif any(word in q for word in ["sum", "total"]):

            value, metric = series.sum(), "total"

        elif any(word in q for word in [
            "count", "how many", "number of"
        ]):

            return (
                f"{label} contains "
                f"{series.count():,} valid numerical values."
            )

        else:
            return None

        return (
            f"The {metric} {label} in your cleaned dataset is "
            f"{value:,.2f}, calculated from "
            f"{series.count():,} valid values."
        )

    # --------------------------------------------------
    # NUMPY COSINE SIMILARITY SEARCH
    # --------------------------------------------------

    def _retrieve(self, question, top_k=5):
        """
        Retrieve relevant customer reviews using
        NumPy cosine similarity.
        """

        if self.index is None or not self.documents:
            return []

        # Generate embedding for the user's question
        query_vector = self._embed(
            [question],
            "RETRIEVAL_QUERY"
        )

        # Both document and query vectors are normalized.
        # Dot product therefore gives cosine similarity.
        scores = self.index @ query_vector[0]

        # Select the top matching reviews
        top_indices = np.argsort(scores)[::-1][
            :min(top_k, len(self.documents))
        ]

        results = []

        for idx in top_indices:

            results.append({
                "text": self.documents[int(idx)],
                "similarity": float(scores[idx])
            })

        return results

    # --------------------------------------------------
    # GENERATE ANSWER USING GEMINI
    # --------------------------------------------------

    def _generate_answer(
        self,
        question,
        retrieved,
        dataframe
    ):

        context = "\n\n".join(
            f"Retrieved review {i + 1}: {item['text']}"
            for i, item in enumerate(retrieved)
        )

        columns = ", ".join(
            self.display_name(column)
            for column in dataframe.columns
        )

        prompt = f"""
You are SmartAnalysis, a careful business intelligence assistant.

Answer the user's question using only the retrieved dataset
evidence below.

Do not invent facts, counts, percentages, causes, or customer opinions.

If the evidence is insufficient, say so clearly.

Summarize recurring themes only when the retrieved reviews support them.

Do not claim the retrieved sample represents every customer.

Dataset columns: {columns}

Retrieved dataset evidence:
{context}

User question: {question}

Give a concise, useful answer grounded in the retrieved reviews.
"""

        response = self.client.models.generate_content(
            model=self.gemini_model,
            contents=prompt
        )

        answer = (response.text or "").strip()

        if not answer:
            raise RuntimeError(
                "Gemini returned an empty answer."
            )

        return answer

    # --------------------------------------------------
    # MAIN QUESTION ANSWERING FUNCTION
    # --------------------------------------------------

    def answer_question(self, question, dataframe):
        """
        Use Pandas for numerical answers and
        Gemini + NumPy retrieval for review-based answers.
        """

        # First try numerical questions
        numeric_answer = self._answer_numeric(
            question,
            dataframe
        )

        if numeric_answer:

            return {
                "success": True,
                "answer": numeric_answer,
                "source": "Pandas dataset calculation"
            }

        # Check whether review-based RAG is available
        if self.index is None:

            return {
                "success": False,
                "answer": (
                    "Review-based RAG is currently unavailable. "
                    f"{self.status.get('message', '')}"
                ),
                "source": "SmartAnalysis"
            }

        # Retrieve relevant customer reviews
        retrieved = self._retrieve(
            question,
            top_k=5
        )

        if not retrieved:

            return {
                "success": True,
                "answer": (
                    "I could not find relevant customer "
                    "reviews for that question."
                ),
                "source": "NumPy retrieval"
            }

        # Generate final answer using Gemini
        answer = self._generate_answer(
            question,
            retrieved,
            dataframe
        )

        return {
            "success": True,
            "answer": answer,
            "source": (
                f"Gemini + NumPy RAG "
                f"({len(retrieved)} retrieved reviews)"
            ),
            "retrieved_count": len(retrieved)
        }
