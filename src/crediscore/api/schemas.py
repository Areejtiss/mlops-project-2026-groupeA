"""Request and response models of the API (contract 3, contract 2 section 10).

`Application` lists the raw fields of contract 2 section 10, explicitly (for
Swagger and mypy): the 23 raw numeric features of `params.features.numeric`,
then DAYS_BIRTH and DAYS_EMPLOYED (the sources of the derived features that
are not features themselves), then the 10 categorical features. A test checks
this list equals `raw_fields(params)`. Every field is optional (None =
missing, imputed by the model). Numbers are strict and finite (no string, no
boolean, no NaN / Infinity); categories are strict strings. `extra="forbid"`
rejects any other key, so CODE_GENDER, SK_ID_CURR, TARGET and the 8 derived
features give a 422.

Usage:
    from crediscore.api.schemas import Application, PredictResponse

    Application(AMT_INCOME_TOTAL=135000.0).model_dump()   # every field, None if absent
"""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field

from crediscore.config import Params, StrictModel
from crediscore.data.schema import DERIVED_FEATURES

Number = Annotated[float | None, Field(strict=True, allow_inf_nan=False)]
Category = Annotated[str | None, Field(strict=True)]
Decision = Literal["ACCEPTE", "A_ETUDIER", "REFUSE"]
ShapUnit = Literal["log_odds", "probability"]
MAX_BATCH = 1000


def raw_fields(params: Params) -> list[str]:
    """The raw request fields implied by params (contract 2 section 10).

    Args:
        params: Validated parameters.

    Returns:
        Raw numeric features, then the sources of the derived features that
        are not features (DAYS_BIRTH, DAYS_EMPLOYED), then the categoricals.
    """
    numeric = [c for c in params.features.numeric if c not in DERIVED_FEATURES]
    sources = [
        s
        for f in params.features.numeric
        if f in DERIVED_FEATURES
        for s in DERIVED_FEATURES[f]
        if s not in params.features.all
    ]
    return numeric + list(dict.fromkeys(sources)) + params.features.categorical


class Application(StrictModel):
    """One credit application: the raw fields, all optional."""

    AMT_INCOME_TOTAL: Number = None
    AMT_CREDIT: Number = None
    AMT_ANNUITY: Number = None
    AMT_GOODS_PRICE: Number = None
    EXT_SOURCE_1: Number = None
    EXT_SOURCE_2: Number = None
    EXT_SOURCE_3: Number = None
    CNT_CHILDREN: Number = None
    CNT_FAM_MEMBERS: Number = None
    REGION_POPULATION_RELATIVE: Number = None
    REGION_RATING_CLIENT_W_CITY: Number = None
    DAYS_REGISTRATION: Number = None
    DAYS_ID_PUBLISH: Number = None
    DAYS_LAST_PHONE_CHANGE: Number = None
    REG_CITY_NOT_WORK_CITY: Number = None
    LIVE_CITY_NOT_WORK_CITY: Number = None
    FLAG_WORK_PHONE: Number = None
    FLAG_PHONE: Number = None
    FLAG_DOCUMENT_3: Number = None
    OBS_30_CNT_SOCIAL_CIRCLE: Number = None
    DEF_30_CNT_SOCIAL_CIRCLE: Number = None
    AMT_REQ_CREDIT_BUREAU_YEAR: Number = None
    TOTALAREA_MODE: Number = None
    DAYS_BIRTH: Number = None
    DAYS_EMPLOYED: Number = None
    NAME_CONTRACT_TYPE: Category = None
    NAME_INCOME_TYPE: Category = None
    NAME_EDUCATION_TYPE: Category = None
    NAME_FAMILY_STATUS: Category = None
    NAME_HOUSING_TYPE: Category = None
    OCCUPATION_TYPE: Category = None
    FLAG_OWN_CAR: Category = None
    FLAG_OWN_REALTY: Category = None
    NAME_TYPE_SUITE: Category = None
    ORGANIZATION_TYPE: Category = None


class BatchRequest(StrictModel):
    """1 to 1 000 applications, scored in one vectorised call."""

    applications: list[Application] = Field(min_length=1, max_length=MAX_BATCH)


class TopFactor(StrictModel):
    """One SHAP factor: original column, raw input value, contribution."""

    feature: str
    value: float | int | str | None
    contribution: float


class PredictResponse(StrictModel):
    """Score of one application (contract 3)."""

    model_version: str
    proba: float = Field(ge=0, le=1)
    decision: Decision
    threshold_low: float
    threshold_high: float
    shap_unit: ShapUnit
    top_factors: list[TopFactor] = Field(min_length=3, max_length=3)


class BatchResponse(StrictModel):
    """Scores of a batch, in the request order."""

    model_version: str
    predictions: list[PredictResponse]


class HealthResponse(StrictModel):
    """Liveness and served version (the Blue/Green script reads it)."""

    status: Literal["healthy", "unavailable"]
    model_version: str | None


class ModelInfo(StrictModel):
    """The served model and its decision thresholds."""

    model_name: str
    model_version: str
    model_uri: str
    threshold_low: float
    threshold_high: float
    shap_unit: ShapUnit
    loaded_at: datetime
