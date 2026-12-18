import copy
import os

import pytest

# The real TAVILY_API_KEY may be in .env. An environment variable wins over .env in
# pydantic-settings, so this empties it for every Settings() the tests build: no test can read
# the real key. Set before any test module imports the code.
os.environ["TAVILY_API_KEY"] = ""


@pytest.fixture(autouse=True)
def no_real_tavily(monkeypatch):
    """Every test: the one function that sends a real Tavily request fails the test instead.
    Tests that exercise Tavily pass their own fake opener."""
    import campaignforge.tools.search as search

    def refuse(request, timeout):
        # pytest.fail raises a BaseException, so no `except Exception` in the code under test
        # (the backup searcher, the tool registry) can swallow it: the test fails.
        pytest.fail(f"real Tavily request attempted to {request.full_url}", pytrace=False)

    monkeypatch.setattr(search, "_tavily_post", refuse)
    yield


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