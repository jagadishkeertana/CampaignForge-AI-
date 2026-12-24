"""Banner tool: a background image (placeholder or FLUX) plus Pillow overlays."""

import base64
import binascii
import hashlib
import io
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Literal, Protocol

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from pydantic import Field, field_validator

from campaignforge.schemas.blueprint import PLATFORM_SPECS
from campaignforge.tools.registry import Tool, ToolArgs, ToolError, discard

# platform name -> (width, height) in pixels, taken from PLATFORM_SPECS (single source of truth)
BANNER_SIZES: dict[str, tuple[int, int]] = {
    platform.value: (width, height) for platform, (_ratio, width, height) in PLATFORM_SPECS.items()
}
DEFAULT_BRAND_COLOR = "#3B82F6"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOGO = Path("data/brand/logo.png")   # scripts/make_logo.py; setting CAMPAIGNFORGE_LOGO
NO_TEXT_SUFFIX = " No text, letters, numbers, watermarks or logos in the image."
MAX_RESPONSE_BYTES = 15_000_000
FONT_CANDIDATES = ("arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "segoeuib.ttf")


class ImageProviderError(Exception):
    """A background image could not be produced. The message is safe to show."""


class ImageProvider(Protocol):
    name: str

    def generate(self, prompt: str, width: int, height: int) -> Image.Image: ...


class PlaceholderImageProvider:
    """Free, offline, deterministic gradient. NOT real generated art."""

    name = "placeholder"

    def generate(self, prompt: str, width: int, height: int) -> Image.Image:
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()

        def tone(i: int) -> int:  # dark enough for white text
            return 25 + digest[i] % 110

        top = (tone(0), tone(1), tone(2))
        bottom = (tone(3), tone(4), tone(5))
        gradient = Image.linear_gradient("L").resize((width, height))
        base = ImageOps.colorize(gradient, black=top, white=bottom).convert("RGBA")
        layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        for i in range(3):
            radius = round(min(width, height) * (0.18 + 0.10 * (digest[6 + i] % 4)))
            cx, cy = digest[10 + i] * width // 255, digest[13 + i] * height // 255
            draw.ellipse(
                (cx - radius, cy - radius, cx + radius, cy + radius),
                fill=(255, 255, 255, 18 + digest[16 + i] % 20),
            )
        return Image.alpha_composite(base, layer).convert("RGB")


Opener = Callable[[urllib.request.Request, float], bytes]


def _urlopen(request: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read(MAX_RESPONSE_BYTES + 1)
    if len(data) > MAX_RESPONSE_BYTES:
        raise ImageProviderError("image response is too large")
    return data


class CloudflareFluxProvider:
    """FLUX.1 schnell on Cloudflare Workers AI, over its REST API.

    UNTESTED against the real service: the response shape is taken from the docs.
    """

    name = "flux"

    def __init__(
        self,
        account_id: str,
        api_token: str,
        *,
        timeout_s: float = 60.0,
        opener: Opener = _urlopen,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9]{8,64}", account_id or ""):
            raise ValueError("Cloudflare account id looks wrong (letters and digits only)")
        if not api_token or not api_token.strip():
            raise ValueError("Cloudflare API token is empty")
        self._url = (
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
            "/ai/run/@cf/black-forest-labs/flux-1-schnell"
        )
        self._token = api_token.strip()
        self._timeout = timeout_s
        self._open = opener

    def generate(self, prompt: str, width: int, height: int) -> Image.Image:
        request = urllib.request.Request(
            self._url,
            data=json.dumps({"prompt": prompt[:2048]}).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
        )
        try:
            raw = self._open(request, self._timeout)
        except urllib.error.HTTPError as exc:  # before URLError: it is a subclass
            raise ImageProviderError(f"Cloudflare returned HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ImageProviderError(f"network problem ({type(exc).__name__})") from None
        return self._decode(raw)

    @staticmethod
    def _decode(raw: bytes) -> Image.Image:
        try:
            if raw[:8] == b"\x89PNG\r\n\x1a\n" or raw[:3] == b"\xff\xd8\xff":
                image_bytes = raw  # the service sent the image itself
            else:
                data = json.loads(raw)
                if not data.get("success", True):
                    raise ImageProviderError("Cloudflare reported an error")
                encoded = (data.get("result") or {}).get("image")
                if not isinstance(encoded, str):
                    raise ImageProviderError("Cloudflare reply had no image")
                image_bytes = base64.b64decode(encoded, validate=True)
            image = Image.open(io.BytesIO(image_bytes))
            image.load()
            return image.convert("RGB")
        except ImageProviderError:
            raise
        except (
            ValueError,
            AttributeError,
            binascii.Error,
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError,
        ):
            raise ImageProviderError("Cloudflare reply was not a usable image") from None


# ---------------------------------------------------------------- drawing helpers


@lru_cache(maxsize=64)
def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)  # Pillow 10.1+
    except TypeError:
        return ImageFont.load_default()


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def contrast_text(color: str) -> tuple[int, int, int]:
    """Black text on light colours, white on dark ones."""
    r, g, b = hex_to_rgb(color)
    return (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (255, 255, 255)


# The fade behind the headline may take the brand's primary colour only when white text on that
# colour has at least this WCAG contrast. The fade is 82% opaque at its strongest, so 7:1 on the
# plain colour still leaves about 4.5:1 there over a pure white photo.
FADE_MIN_CONTRAST = 7.0
FADE_BLACK = (0, 0, 0)


def white_contrast(rgb: tuple[float, float, float]) -> float:
    """WCAG contrast ratio of white text on this colour (1 to 21)."""
    def linear(value: float) -> float:
        c = value / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(v) for v in rgb)
    return 1.05 / (0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05)


def fade_color(primary: str | None, accent: str) -> tuple[int, int, int]:
    """The colour of the fade behind the headline: the primary brand colour, or black when it is
    missing, the same as the accent (the CTA badge would vanish into it) or too light."""
    if primary is None or primary.upper() == accent.upper():
        return FADE_BLACK
    rgb = hex_to_rgb(primary)
    return rgb if white_contrast(rgb) >= FADE_MIN_CONTRAST else FADE_BLACK


def line_height(draw: ImageDraw.ImageDraw, font) -> int:
    box = draw.textbbox((0, 0), "Ag", font=font)
    return round((box[3] - box[1]) * 1.3)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    def fits(s: str) -> bool:
        return draw.textlength(s, font=font) <= max_width

    lines: list[str] = []
    current = ""
    for word in text.split():
        while word and not fits(word):  # a single word wider than the box
            cut = len(word)
            while cut > 1 and not fits(word[:cut]):
                cut -= 1
            if current:
                lines.append(current)
                current = ""
            lines.append(word[:cut])
            word = word[cut:]
        if not word:
            continue
        trial = f"{current} {word}".strip()
        if fits(trial):
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _shorten(draw, text: str, font, max_width: int) -> str:
    while text and draw.textlength(text + "...", font=font) > max_width:
        text = text[:-1]
    return (text.rstrip() + "...") if text else "..."


def fit_block(draw, text, max_width, max_height, start, minimum, max_lines):
    """Largest font (from start down to minimum) whose wrapped text fits the box."""
    size = start
    while True:
        font = load_font(size)
        lines = wrap_text(draw, text, font, max_width)
        height = line_height(draw, font)
        if len(lines) <= max_lines and len(lines) * height <= max_height:
            return font, lines, height
        if size <= minimum:
            break
        size = max(minimum, size - 4)
    keep = max(1, min(max_lines, max_height // height))
    kept = lines[:keep]
    if len(lines) > keep:
        kept[-1] = _shorten(draw, kept[-1], font, max_width)
    return font, kept, height


def fit_line(draw, text, max_width, start, minimum):
    size = start
    while True:
        font = load_font(size)
        if draw.textlength(text, font=font) <= max_width:
            return font, text
        if size <= minimum:
            return font, _shorten(draw, text, font, max_width)
        size = max(minimum, size - 2)


# ---------------------------------------------------------------- the tool


class BannerArgs(ToolArgs):
    platform: Literal["linkedin", "instagram", "youtube"]
    headline: str = Field(min_length=1, max_length=120)
    cta: str = Field(min_length=1, max_length=40)
    visual_prompt: str = Field(min_length=3, max_length=1000)
    brand_color: str = Field(
        default=DEFAULT_BRAND_COLOR, pattern=r"^#[0-9A-Fa-f]{6}$",
        description="CTA badge colour as #RRGGBB.",
    )
    primary_color: str | None = Field(
        default=None, pattern=r"^#[0-9A-Fa-f]{6}$",
        description="Primary brand colour as #RRGGBB: tints the dark fade behind the headline.",
    )

    @field_validator("headline", "cta", "visual_prompt", mode="after")
    @classmethod
    def tidy(cls, value: str) -> str:
        value = " ".join(value.split())  # no newlines or runs of spaces
        if not value:
            raise ValueError("must not be blank")
        return value


def load_logo(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            return image.convert("RGBA")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError(f"logo {path} is not a readable image") from exc


def resolve_logo(value: str | Path | None) -> Path | None:
    """A logo setting as a path: as given, else relative to the project folder (so the default
    works from any working directory). None or blank = no logo."""
    if value is None or not str(value).strip():
        return None
    path = Path(str(value).strip())
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


def logo_or_warning(path: Path | None) -> tuple[Path | None, str | None]:
    """(path, None) for a usable logo; (None, warning) for a missing or unreadable one, so a
    bad logo setting costs the watermark, not the run (Phase C fix 9)."""
    if path is None:
        return None, None
    if not Path(path).is_file():
        return None, f"Logo {Path(path).as_posix()} not found; banners have no logo watermark (CAMPAIGNFORGE_LOGO)."
    try:
        load_logo(Path(path))
    except ValueError:
        return None, f"Logo {Path(path).as_posix()} is not a readable image; banners have no logo watermark."
    return Path(path), None


def compose(background: Image.Image, args: BannerArgs, logo: Image.Image | None):
    width, height = background.size
    margin = round(min(width, height) * 0.06)
    image = background.convert("RGBA")

    # dark fade at the bottom so white text stays readable on any background; in the primary
    # brand colour when that is dark enough (fade_color)
    scrim_h = round(height * 0.6)
    alpha = Image.linear_gradient("L").resize((width, scrim_h)).point(lambda v: v * 210 // 255)
    scrim = Image.new("RGBA", (width, scrim_h), fade_color(args.primary_color, args.brand_color) + (255,))
    scrim.putalpha(alpha)
    image.alpha_composite(scrim, (0, height - scrim_h))

    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    max_width = width - 2 * margin

    cta_size = max(20, round(min(width, height) * 0.035))
    pad_x, pad_y = round(cta_size * 0.9), round(cta_size * 0.5)
    cta_font, cta_text = fit_line(draw, args.cta, max_width - 2 * pad_x, cta_size, 14)
    box = draw.textbbox((0, 0), cta_text, font=cta_font)
    badge_w, badge_h = box[2] - box[0] + 2 * pad_x, box[3] - box[1] + 2 * pad_y
    badge_top = height - margin - badge_h
    draw.rounded_rectangle(
        (margin, badge_top, margin + badge_w, badge_top + badge_h),
        radius=badge_h // 2,
        fill=hex_to_rgb(args.brand_color) + (255,),
    )
    draw.text(
        (margin + pad_x - box[0], badge_top + pad_y - box[1]),
        cta_text, font=cta_font, fill=contrast_text(args.brand_color),
    )

    gap = round(cta_size * 0.8)
    room = badge_top - gap - round(height * 0.30)
    font, lines, step = fit_block(
        draw, args.headline, max_width, max(room, 1),
        start=round(min(width, height) * 0.085), minimum=22, max_lines=4,
    )
    y = badge_top - gap - len(lines) * step
    for line in lines:
        draw.text((margin + 2, y + 2), line, font=font, fill=(0, 0, 0, 170))
        draw.text((margin, y), line, font=font, fill=(255, 255, 255, 255))
        y += step

    if logo is not None:  # watermark, top right
        small = logo.copy()
        small.thumbnail((round(width * 0.16), round(height * 0.12)))
        mask = small.getchannel("A").point(lambda a: a * 85 // 100)
        layer.paste(small, (width - margin - small.width, margin), mask)

    image.alpha_composite(layer)
    return image.convert("RGB")


def banner_filename(args: BannerArgs) -> str:
    parts = [args.platform, args.headline, args.cta, args.visual_prompt, args.brand_color.upper()]
    if args.primary_color is not None:   # without one, names stay as they were
        parts.append(args.primary_color.upper())
    key = json.dumps(parts)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    slug = re.sub(r"[^a-z0-9]+", "-", args.headline.lower()).strip("-")[:30] or "banner"
    return f"{args.platform}_{slug}_{digest}.png"  # same inputs, same file


def build_banner_tool(
    output_dir: Path = Path("outputs"),
    image_provider: ImageProvider | None = None,
    logo_path: Path | None = None,
) -> Tool[BannerArgs]:
    """The caller (not the model) chooses the provider, logo and output folder."""
    provider = image_provider or PlaceholderImageProvider()
    fallback = PlaceholderImageProvider()
    logo = load_logo(logo_path) if logo_path else None  # fail early if it is bad
    banner_dir = output_dir / "banners"

    def background_for(args: BannerArgs, size: tuple[int, int]):
        """Returns the image and a label saying where it came from."""
        prompt = args.visual_prompt + NO_TEXT_SUFFIX
        try:
            image = provider.generate(prompt, *size)
            if not isinstance(image, Image.Image):
                raise ImageProviderError("provider did not return an image")
            return ImageOps.fit(image.convert("RGB"), size, Image.Resampling.LANCZOS), (
                provider.name
            )
        except ImageProviderError as exc:
            if provider is fallback or provider.name == fallback.name:
                raise ToolError(f"background image failed: {exc}") from exc
            image = fallback.generate(prompt, *size)
            return image, f"placeholder (fallback: {exc})"

    def handler(args: BannerArgs) -> dict:
        size = BANNER_SIZES[args.platform]
        background, source = background_for(args, size)
        final = compose(background, args, logo)

        path = banner_dir / banner_filename(args)
        temp = path.with_suffix(".tmp")
        try:
            banner_dir.mkdir(parents=True, exist_ok=True)
            final.save(temp, format="PNG", optimize=True)
            os.replace(temp, path)  # never leave a half-written banner
        except OSError as exc:
            discard(temp)
            raise ToolError(f"could not save the banner ({type(exc).__name__})") from exc
        return {
            "path": path.as_posix(),
            "platform": args.platform,
            "width_px": size[0],
            "height_px": size[1],
            "background_source": source,
            "logo_applied": logo is not None,   # the watermark is on this banner
        }

    return Tool(
        name="generate_banner",
        description=(
            "Create a marketing banner image at the exact size for a platform, with a "
            "headline and call-to-action badge drawn on a generated background. Use the "
            "headline, cta and visual_prompt from the creative brief unchanged."
        ),
        args_model=BannerArgs,
        handler=handler,
    )
