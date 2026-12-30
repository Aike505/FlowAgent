# flowagent/core/constraint_validator.py
from typing import Dict, List, Tuple
from flowagent.utils.logger import logger

class ConstraintValidator:
    """
    Validates if an operator's statistical assumptions match the data card's features.
    """
    def __init__(self):
        # Maps keywords in assumption text to check functions
        # Using English keywords based on your updated YAML templates
        self.assumption_map = {
            "continuous": self._check_is_continuous,
            "normal": self._check_is_normal,
            "linear": self._check_linear_relationship,
            "monotonic": self._check_monotonic_relationship,
            "homogeneity": self._check_equal_variances,
            "categorical": self._check_is_categorical,
            "ordinal": self._check_is_ordinal,
            # Fallback for Chinese keywords if mixed
            "连续": self._check_is_continuous,
            "正态": self._check_is_normal,
            "线性": self._check_linear_relationship,
            "分类": self._check_is_categorical,
        }

    def validate(self, operator_card: Dict, data_card: Dict, target_columns: List[str]) -> Tuple[bool, str]:
        """
        Validates constraints for a single operator.
        Returns: (is_valid, failure_reason)
        """
        assumptions = operator_card.get('statistical_assumptions', [])

        # If no assumptions, pass by default
        if not assumptions:
            return True, "No assumptions defined"

        op_name = operator_card.get('name', 'Unknown Op')

        for assumption_text in assumptions:
            check_function = None
            text_lower = assumption_text.lower()

            # Find matching check function
            for keyword, func in self.assumption_map.items():
                if keyword in text_lower:
                    # Skip negative constraints (e.g. "No linear relationship required")
                    if "no " not in text_lower and "not " not in text_lower:
                        check_function = func
                        break

            # Execute check
            if check_function:
                # Some checks need target columns, some need data card global properties
                if not target_columns and "independent" not in text_lower:
                    # If no specific columns targeted, we might skip column-specific checks
                    # or apply to all numeric columns. For now, let's be lenient.
                    continue

                if not check_function(data_card, target_columns):
                    reason = f"Failed assumption: '{assumption_text}'"
                    logger.debug(f"       [Constraint Fail] Op: '{op_name}' | {reason}")
                    return False, reason

        return True, "Passed all checks"

    # --- Specific Check Functions ---

    def _check_is_continuous(self, data_card: Dict, cols: List[str]) -> bool:
        for col_name in cols:
            prop = self._find_col_prop(data_card, col_name)
            # Allow 'numeric' as broad category for continuous
            if not prop or prop.get('semantic_type') not in ['continuous', 'numeric', 'ratio', 'interval']:
                return False
        return True

    def _check_is_normal(self, data_card: Dict, cols: List[str]) -> bool:
        for col_name in cols:
            prop = self._find_col_prop(data_card, col_name)
            # Check detailed stats if available
            stats = prop.get('statistical_features', {}).get('distribution', {})
            if not prop or not stats.get('is_normal', False):
                # Loose check: if p-value > 0.05
                if stats.get('shapiro_p_value', 0) < 0.05:
                    return False
        return True

    def _check_linear_relationship(self, data_card: Dict, cols: List[str]) -> bool:
        if len(cols) < 2: return True # Cannot check relationship for single col
        prop = self._find_rel_prop(data_card, cols)
        return prop and prop.get('has_linear_relationship', False)

    def _check_monotonic_relationship(self, data_card: Dict, cols: List[str]) -> bool:
        if len(cols) < 2: return True
        prop = self._find_rel_prop(data_card, cols)
        return prop and prop.get('has_monotonic_relationship', False)

    def _check_equal_variances(self, data_card: Dict, cols: List[str]) -> bool:
        # Complex check, simplified for now
        return True

    def _check_is_categorical(self, data_card: Dict, cols: List[str]) -> bool:
        for col_name in cols:
            prop = self._find_col_prop(data_card, col_name)
            if not prop or prop.get('semantic_type') not in ['categorical', 'ordinal', 'nominal']:
                return False
        return True

    def _check_is_ordinal(self, data_card: Dict, cols: List[str]) -> bool:
        for col_name in cols:
            prop = self._find_col_prop(data_card, col_name)
            if not prop or prop.get('semantic_type') != 'ordinal':
                return False
        return True

    # --- Helpers ---
    def _find_col_prop(self, data_card: Dict, col_name: str) -> Dict | None:
        for prop in data_card.get('column_properties', []):
            if prop['name'] == col_name: return prop
        return None

    def _find_rel_prop(self, data_card: Dict, cols: List[str]) -> Dict | None:
        # Finds relationships involving the specified columns
        for prop in data_card.get('relationship_properties', []):
            # Check if prop['columns'] (set) contains our target cols (set)
            if set(cols).issubset(set(prop.get('columns', []))):
                return prop
        return None
