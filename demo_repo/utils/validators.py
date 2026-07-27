"""Validation helpers for emails, passwords, and related fields."""

import re
from typing import Dict, List


EMAIL_PATTERN = re.compile(
    r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
)


def validate_email(email: str) -> bool:
    """Check whether an email string matches a basic RFC-style pattern.

    Args:
        email: Candidate email address.

    Returns:
        True if the email appears valid, False otherwise.
    """
    if not email or not isinstance(email, str):
        return False
    return bool(EMAIL_PATTERN.match(email.strip()))


def validate_password_strength(password: str) -> Dict[str, object]:
    """Evaluate password strength against common security rules.

    Rules:
        - At least 8 characters
        - Contains at least one uppercase letter
        - Contains at least one lowercase letter
        - Contains at least one digit
        - Contains at least one special character

    Args:
        password: Candidate password string.

    Returns:
        Dict with keys:
            is_valid (bool), score (int 0-5), issues (list of str).
    """
    issues: List[str] = []
    score = 0

    if not password or not isinstance(password, str):
        return {"is_valid": False, "score": 0, "issues": ["Password is required"]}

    if len(password) >= 8:
        score += 1
    else:
        issues.append("Must be at least 8 characters")

    if re.search(r"[A-Z]", password):
        score += 1
    else:
        issues.append("Must contain an uppercase letter")

    if re.search(r"[a-z]", password):
        score += 1
    else:
        issues.append("Must contain a lowercase letter")

    if re.search(r"\d", password):
        score += 1
    else:
        issues.append("Must contain a digit")

    if re.search(r"[!@#$%^&*(),.?\":{}|<>_\-+=\[\]\\;/]", password):
        score += 1
    else:
        issues.append("Must contain a special character")

    return {
        "is_valid": len(issues) == 0,
        "score": score,
        "issues": issues,
    }


def sanitize_string(value: str, max_length: int = 255) -> str:
    """Strip whitespace and truncate a string to max_length.

    Args:
        value: Input string.
        max_length: Maximum allowed length after stripping.

    Returns:
        Sanitized string.
    """
    if value is None:
        return ""
    cleaned = str(value).strip()
    return cleaned[:max_length]
