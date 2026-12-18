"""One live Cloudflare FLUX image, to check the keys and the reply format before a real run.

    .venv\\Scripts\\python scripts\\check_flux.py

Uses the project's own settings (CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN from .env) and
CloudflareFluxProvider, makes exactly ONE request, and saves outputs\\flux_check.png.
Prints the image size, or one line saying what went wrong. Never prints a key.
Exit codes: 0 image saved, 1 the service failed, 2 settings missing or wrong.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from campaignforge.config import ConfigError, get_settings  # noqa: E402
from campaignforge.tools.banner import CloudflareFluxProvider, ImageProviderError  # noqa: E402

PROMPT = ("Abstract dark navy gradient with soft blue light streaks and gentle depth, "
          "no text, no letters, no logos")
OUT = ROOT / "outputs" / "flux_check.png"


def main() -> int:
    try:
        settings = get_settings()
        account, token = settings.require_cloudflare()
        provider = CloudflareFluxProvider(account, token, timeout_s=settings.request_timeout_s)
    except (ConfigError, ValueError) as exc:  # messages never contain the key values
        print(f"FLUX check: settings problem: {exc}")
        return 2
    try:
        image = provider.generate(PROMPT, 1024, 1024)
    except ImageProviderError as exc:  # e.g. "Cloudflare returned HTTP 401", no token inside
        print(f"FLUX check: failed: {exc}")
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT, format="PNG")
    print(f"FLUX check: OK, {image.width}x{image.height} image saved to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
