"""Question generation categories and difficulty rubric."""
from enum import StrEnum


class Family(StrEnum):
    DESCRIPTIVE = "descriptive"
    DATA_QUALITY = "data_quality"
    TRANSFORMATION = "transformation"
    ASSOCIATION = "association"
    INFERENCE = "inference"
    PREDICTION = "prediction"
    CLUSTERING = "clustering"
    DIMENSION_REDUCTION = "dimension_reduction"
    TEMPORAL = "temporal"
    VISUALIZATION = "visualization"
    DIAGNOSTIC = "diagnostic"
    PRESCRIPTIVE = "prescriptive"



RUBRIC={
    1:dict(label='L1',requirement='Single table, one direct analysis or visualization',dimensions=['single_method']),
    2:dict(label='L2',requirement='One preparation step followed by analysis or visualization',dimensions=['data_preparation','parameter_contract']),
    3:dict(label='L3',requirement='Dependent methods or statistical analysis with explicit method parameters',dimensions=['method_composition','intermediate_state','diagnostics']),
    4:dict(label='L4',requirement='Model training and evaluation, temporal order or advanced statistical assumptions',dimensions=['evaluation_protocol','state_dependencies','robustness']),
    5:dict(label='L5',requirement='Combine multiple complex factors such as model state, multi-table dependencies, diagnosis or multiple results',dimensions=['global_objective','constraints','method_composition','uncertainty'])}

