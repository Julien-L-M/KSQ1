"""Shared NetCDF variable-name validation for the L1 and L2 workflows."""

import re


VARIABLE_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*$")


def is_valid_variable_name(name):
    """Return whether a variable name has the repository's portable form."""
    return bool(VARIABLE_NAME_PATTERN.fullmatch(str(name)))