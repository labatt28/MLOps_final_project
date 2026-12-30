"""Interface contract shared by training and serving.

Any change here bumps CONTRACT_VERSION and needs the OK of both team members.
"""

from typing import Literal

from pydantic import BaseModel, Field

CONTRACT_VERSION = "1.0"

TARGET = "y"

# Exact category lists (training and serving use the same ones: no training-serving skew).
CATEGORIES: dict[str, list[str]] = {
    "job": [
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    ],
    "marital": ["divorced", "married", "single", "unknown"],
    "education": [
        "basic.4y",
        "basic.6y",
        "basic.9y",
        "high.school",
        "illiterate",
        "professional.course",
        "university.degree",
        "unknown",
    ],
    "default": ["no", "yes", "unknown"],
    "housing": ["no", "yes", "unknown"],
    "loan": ["no", "yes", "unknown"],
    "contact": ["cellular", "telephone"],
    "poutcome": ["failure", "nonexistent", "success"],
}

# Model input features, in the exact order the model receives them.
FEATURES: list[str] = [
    # client
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    # campaign
    "contact",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    # macroeconomic context
    "emp_var_rate",
    "cons_price_idx",
    "cons_conf_idx",
    "euribor3m",
    "nr_employed",
]

CATEGORICAL: list[str] = [f for f in FEATURES if f in CATEGORIES]
NUMERIC: list[str] = [f for f in FEATURES if f not in CATEGORIES]

# Columns of the raw UCI file that are dropped.
# duration is only known after the call ends (data leakage); month and day_of_week are dropped
# because they encode the calendar of the campaign, not the client.
DROPPED_RAW_COLUMNS: list[str] = ["duration", "month", "day_of_week"]

# pdays == 999 means "never contacted before": it becomes a missing value.
PDAYS_NEVER_CONTACTED = 999

# Protected attribute used for fairness: age groups.
AGE_BINS: list[float] = [0, 30, 60, float("inf")]
AGE_GROUPS: list[str] = ["<30", "30-59", ">=60"]


class ClientFeatures(BaseModel):
    """Body of POST /predict and POST /explain: the 17 features of one client."""

    age: int = Field(ge=17, le=100, examples=[41])
    job: Literal[*CATEGORIES["job"]] = Field(examples=["technician"])
    marital: Literal[*CATEGORIES["marital"]] = Field(examples=["married"])
    education: Literal[*CATEGORIES["education"]] = Field(examples=["university.degree"])
    default: Literal[*CATEGORIES["default"]] = Field(examples=["no"])
    housing: Literal[*CATEGORIES["housing"]] = Field(examples=["yes"])
    loan: Literal[*CATEGORIES["loan"]] = Field(examples=["no"])
    contact: Literal[*CATEGORIES["contact"]] = Field(examples=["cellular"])
    campaign: int = Field(ge=1, examples=[2])
    pdays: int = Field(ge=0, examples=[999])
    previous: int = Field(ge=0, examples=[0])
    poutcome: Literal[*CATEGORIES["poutcome"]] = Field(examples=["nonexistent"])
    emp_var_rate: float = Field(examples=[-1.8])
    cons_price_idx: float = Field(examples=[92.89])
    cons_conf_idx: float = Field(examples=[-46.2])
    euribor3m: float = Field(examples=[1.3])
    nr_employed: float = Field(examples=[5099.1])


class ExplainRequest(ClientFeatures):
    """Body of POST /explain."""

    top_k: int = Field(default=8, ge=1, le=len(FEATURES))


class PredictionOut(BaseModel):
    """Response of POST /predict."""

    probability: float
    prediction: Literal[0, 1]
    label: Literal["no", "yes"]
    threshold: float
    model_version: str


class Contribution(BaseModel):
    feature: str
    value: float | str | None
    shap: float


class ExplanationOut(BaseModel):
    """Response of POST /explain. base_value and shap are in log-odds."""

    probability: float
    base_value: float
    contributions: list[Contribution]


class HealthOut(BaseModel):
    """Response of GET /health."""

    status: Literal["ok"]
    model_version: str
    threshold: float
