"""The website's multimodal interpretation: the sign from the hand-only sign
model paired with the facial expression from the separate facial-affect
model (src/facial_affect.py), e.g. "REALLY · Facial expression: Surprise".

The two models run independently - the sign model never sees the face
label - and the pairing is plain: the sign and the expression are shown side
by side, never converted into a contextual word ("doubtful", "frustrated").
No sign x emotion interpretation table has been validated, so any such
reading stays an illustrative example for the report, not an output.

Rules:
* sign below the rejection threshold -> no interpretation ("no sign result");
  the expression is still reported in the facial panel.
* sign accepted, face found -> "SIGN · Facial expression: Label".
* sign accepted, no face in any sampled frame -> "... no face detected".
* sign accepted, affect stage off or failed to load -> "... not available".
"""

from __future__ import annotations

SEPARATOR = " · "
EXPRESSION_TEXT = {"no_face": "no face detected", "unavailable": "not available"}


def combine(sign: str, accepted: bool, affect: dict) -> dict:
    """sign: display name of the top-1 sign (e.g. "Really"); accepted: the
    top-1 score passed the rejection threshold; affect: the result's
    facial_analysis["affect"] entry."""
    if affect.get("status") == "experimental":
        expression = affect.get("prediction")  # None when no face was found
        expression_status = "detected" if expression else "no_face"
    else:
        expression, expression_status = None, "unavailable"

    if not accepted:
        return {"status": "no_sign_result", "sign": None, "expression": expression,
                "expression_status": expression_status, "text": None}
    expression_text = expression.capitalize() if expression else EXPRESSION_TEXT[expression_status]
    return {
        "status": "sign_and_expression" if expression else "sign_only",
        "sign": sign,
        "expression": expression,
        "expression_status": expression_status,
        "text": f"{sign.upper()}{SEPARATOR}Facial expression: {expression_text}",
    }
