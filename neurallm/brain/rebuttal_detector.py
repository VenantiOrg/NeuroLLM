"""
Rebuttal Detector.

Detects when a user is correcting the model's response.
"""

import re
from typing import Optional, Tuple


# Patterns that indicate user is correcting the model
REBUTTAL_PATTERNS = [
    (r"^no[,.]?\s+(?:it'?s|it\s+is|that'?s|the)", "negation"),
    (r"^wrong[,.]?\s", "explicit_wrong"),
    (r"^that'?s\s+(not\s+)?(correct|right|wrong|incorrect)", "correctness"),
    (r"^actually[,.]?\s", "actually"),
    (r"^the\s+(correct|right)\s+answer\s+is", "correct_answer"),
    (r"^not\s+quite", "not_quite"),
    (r"^close[,.]?\s+but", "close_but"),
    (r"^i\s+meant", "clarification"),
    (r"^let\s+me\s+correct", "explicit_correction"),
]

# Patterns to extract the correct answer from rebuttal
CORRECTION_EXTRACTORS = [
    r"(?:it'?s|that'?s|is)\s+(.+?)(?:\.|$)",
    r"the\s+(?:correct|right)\s+answer\s+is\s+(.+?)(?:\.|$)",
    r"should\s+be\s+(.+?)(?:\.|$)",
]


def detect_rebuttal(user_message: str) -> bool:
    """
    Check if user message is a correction/rebuttal.
    
    Args:
        user_message: The user's message
        
    Returns:
        True if this appears to be a correction
    """
    msg_lower = user_message.lower().strip()
    
    for pattern, _ in REBUTTAL_PATTERNS:
        if re.match(pattern, msg_lower):
            return True
    
    return False


def extract_correction(user_message: str) -> Optional[str]:
    """
    Extract the correct answer from a rebuttal message.
    
    Args:
        user_message: The user's correction message
        
    Returns:
        The extracted correct answer, or None if can't extract
    """
    msg_lower = user_message.lower().strip()
    
    for pattern in CORRECTION_EXTRACTORS:
        match = re.search(pattern, msg_lower)
        if match:
            return match.group(1).strip()
    
    # If no pattern matches, return everything after common prefixes
    for prefix_pattern, _ in REBUTTAL_PATTERNS:
        match = re.match(prefix_pattern, msg_lower)
        if match:
            remaining = msg_lower[match.end():].strip()
            if remaining:
                return remaining
    
    return None


def analyze_rebuttal(user_message: str) -> Tuple[bool, Optional[str], str]:
    """
    Full analysis of a potential rebuttal.
    
    Args:
        user_message: The user's message
        
    Returns:
        Tuple of (is_rebuttal, extracted_correction, rebuttal_type)
    """
    msg_lower = user_message.lower().strip()
    
    for pattern, rebuttal_type in REBUTTAL_PATTERNS:
        if re.match(pattern, msg_lower):
            correction = extract_correction(user_message)
            return True, correction, rebuttal_type
    
    return False, None, "none"
