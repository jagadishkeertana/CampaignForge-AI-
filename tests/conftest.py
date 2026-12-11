import copy

import pytest

VALID_BLUEPRINT = {
    "campaign_name": "Pipeline Clarity Launch",
    "objective": "lead_generation",
    "duration_days": 14,
    "total_budget_usd": 12000,
    "target_audience": {
        "persona": "RevOps and sales operations leaders",
        "industry": "B2B SaaS",
        "company_size": "50-500 employees",
        "pain_points": ["Unreliable forecasts", "Manual reporting"],
    },
    "channel_split": {"youtube_pct": 25, "instagram_pct": 30, "linkedin_pct": 45},
    "creative_briefs": [
        {
            "platform": "linkedin",
            "headline": "Know which deals will close",
            "primary_text": "Most teams learn a deal is at risk too late. See it sooner.",
            "cta": "Book a demo",
            "visual_prompt": "Abstract dark navy gradient with soft blue light streaks",
        },
        {
            "platform": "instagram",
            "headline": "Forecast with confidence",
            "primary_text": "Turn your pipeline from a guess into a plan. Swipe to see how.",
            "cta": "Learn more",
            "visual_prompt": "Bright minimal geometric shapes in blue tones on a clean background",
        },
        {
            "platform": "youtube",
            "headline": "Pipeline clarity in 30 seconds",
            "primary_text": "Open with a question about missed forecasts, then show the fix.",
            "cta": "Watch now",
            "visual_prompt": "Cinematic abstract data-wave pattern in deep blue and white",
        },
    ],
    "assumptions": ["Budget and duration were taken from the request defaults"],
}


@pytest.fixture
def valid_blueprint():
    return copy.deepcopy(VALID_BLUEPRINT)