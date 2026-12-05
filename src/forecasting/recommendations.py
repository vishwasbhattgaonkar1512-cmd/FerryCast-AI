"""Operational decision-support recommendation engine for FerryCast-AI.

Recommendations are statistical decision-support guidance for Parks, Forestry &
Recreation staff, not autonomous scheduling commands.
"""

from typing import List


def generate_recommendations(
    target_col: str,
    predicted_value: float,
    lower_bound: float,
    upper_bound: float,
    demand_level: str,
    current_value: float,
) -> List[str]:
    """Generate actionable, measurable operational recommendations."""
    recs: List[str] = []
    width = upper_bound - lower_bound

    if demand_level in ("Critical Demand", "High Demand"):
        recs.append(
            f"Elevated statistical demand ({demand_level}: {predicted_value:.0f} predicted {target_col}). "
            "Validate against actual bookings, vessel capacity, and terminal staffing before adjusting operations."
        )
        recs.append(
            "Review terminal queue readiness and boarding flow subject to operational supervisor confirmation."
        )
    elif demand_level == "Elevated Demand":
        recs.append(
            f"Monitor {target_col} ({predicted_value:.0f} predicted) alongside live bookings and vessel capacity."
        )
    else:
        recs.append(
            f"Typical statistical demand ({predicted_value:.0f} predicted {target_col}); "
            "maintain standard monitoring subject to operational schedules."
        )

    if current_value > 0 and predicted_value > current_value * 1.5:
        recs.append(
            f"Rapid demand increase detected (+{((predicted_value / current_value) - 1) * 100:.0f}% vs. current interval)."
        )

    if width > max(50.0, predicted_value * 0.8):
        recs.append(
            f"High forecast uncertainty (90% interval width: {width:.0f} tickets). "
            "Maintain flexible standby capacity."
        )

    return recs
