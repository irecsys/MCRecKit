"""Define model families and reserved interaction fields."""

# @Time : 2024/10/24
# @Author : Yong Zheng


from enum import Enum
from recbole.utils.enum_type import ModelType as RecBoleModelType


class MCModelType(Enum):
    """Extend RecBole model family identifiers with multi-criteria recommendation."""
    GENERAL = RecBoleModelType.GENERAL.value
    SEQUENTIAL = RecBoleModelType.SEQUENTIAL.value
    CONTEXT = RecBoleModelType.CONTEXT.value
    KNOWLEDGE = RecBoleModelType.KNOWLEDGE.value
    TRADITIONAL = RecBoleModelType.TRADITIONAL.value
    DECISIONTREE = RecBoleModelType.DECISIONTREE.value
    MULTICRITERIA = 7


class CustomColumn(Enum):
    """Name the synthetic criterion-vector and ranking-score columns."""
    CRITERIA_VECTOR = 'criteria_vector'
    RANKING_SCORE = 'ranking_score'
