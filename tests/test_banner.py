import base64
import io
import json
import urllib.error

import pytest
from PIL import Image

from campaignforge.llm.tool_types import ToolCall
from campaignforge.tools.banner import (
    BANNER_SIZES,
    CloudflareFluxProvider,
    ImageProviderError,
    PlaceholderImageProvider,
    build_banner_tool,
    contrast_text,
    hex_to_rgb,
    wrap_text,
)
from campaignforge.tools.registry import ToolRegistry

ARGS = {
    "platform": "linkedin",
    "headline": "Optimize Your Business Operations",
    "cta": "Book a demo",
    "visual_prompt": "A modern office with soft light",
}


def make(tmp_path, **kwargs):
    registry = ToolRegistry()
    registry.register(build_banner_tool(output_dir=tmp_path, **kwargs))
    return lambda **changes: registry.execute(
        ToolCall(name="generate_banner", args={**ARGS, **changes})
    )


def png_bytes(size=(64, 32), color=(200, 30, 30)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


class Fixed:
    name = "fixed"

    def __init__(self, image=None, error=None):
        self.image, self.error = image, error

    def generate(self, prompt, width, height):
        if self.error:
            raise self.error
        return self.image


@pytest.mark.parametrize("platform", BANNER_SIZES)
def test_every_platform_gets_its_exact_size(tmp_path, platform):
    result = make(tmp_path)(platform=platform)
    assert result.ok
    with Image.open(result.data["path"]) as image:
        assert image.size == BANNER_SIZES[platform]
        assert image.format == "PNG"
    assert result.data["background_source"] == "placeholder"


def test_same_inputs_give_same_file_and_new_inputs_a_new_one(tmp_path):
    run = make(tmp_path)
    first, again, other = run(), run(), run(headline="Something else")
    assert first.data["path"] == again.data["path"]
    assert first.data["path"] != other.data["path"]
    assert len(list((tmp_path / "banners").iterdir())) == 2  # no .tmp leftovers


def test_text_changes_the_picture_and_badge_uses_brand_colour(tmp_path):
    result = make(tmp_path)(brand_color="#FF0000")
    background = PlaceholderImageProvider().generate(
        ARGS["visual_prompt"] + " No text, letters, numbers, watermarks or logos in the image.",
        *BANNER_SIZES["linkedin"],
    )
    with Image.open(result.data["path"]) as image:
        colours = dict((c, n) for n, c in image.getcolors(maxcolors=image.width * image.height))
        assert colours.get((255, 0, 0), 0) > 500  # the badge
        assert image.tobytes() != background.tobytes()


@pytest.mark.parametrize(
    "headline",
    ["W" * 120, "word " * 24, "x" * 100 + " tiny", "Gestión ünïcode señal", "日本語のテスト見出し"],
)
def test_awkward_headlines_never_crash(tmp_path, headline):
    result = make(tmp_path)(headline=headline[:120])
    assert result.ok
    with Image.open(result.data["path"]) as image:
        assert image.size == BANNER_SIZES["linkedin"]


def test_newlines_and_spaces_are_tidied(tmp_path):
    result = make(tmp_path)(headline="  Two\nlines   here  ")
    assert result.ok


@pytest.mark.parametrize(
    "changes",
    [
        {"headline": ""}, {"headline": "   "}, {"headline": "x" * 121},
        {"cta": ""}, {"cta": "x" * 41}, {"visual_prompt": "ab"},
        {"brand_color": "red"}, {"brand_color": "#12345"}, {"platform": "tiktok"},
        {"output_path": "C:/x.png"},
    ],
)
def test_bad_arguments_write_nothing(tmp_path, changes):
    assert not make(tmp_path)(**changes).ok
    assert not (tmp_path / "banners").exists()


def test_logo_is_drawn_top_right(tmp_path):
    logo = tmp_path / "logo.png"
    Image.new("RGBA", (200, 100), (255, 0, 255, 255)).save(logo)
    with_logo = make(tmp_path / "a", logo_path=logo)()
    without = make(tmp_path / "b")()
    with Image.open(with_logo.data["path"]) as a, Image.open(without.data["path"]) as b:
        corner = (a.width - 120, 60)
        assert a.getpixel(corner) != b.getpixel(corner)


def test_bad_logo_fails_at_build_time(tmp_path):
    with pytest.raises(ValueError):
        build_banner_tool(output_dir=tmp_path, logo_path=tmp_path / "missing.png")
    (tmp_path / "text.png").write_text("not an image")
    with pytest.raises(ValueError):
        build_banner_tool(output_dir=tmp_path, logo_path=tmp_path / "text.png")


def test_failed_provider_falls_back_and_says_so(tmp_path):
    result = make(tmp_path, image_provider=Fixed(error=ImageProviderError("HTTP 429")))()
    assert result.ok
    assert result.data["background_source"].startswith("placeholder (fallback: HTTP 429")


def test_provider_returning_junk_is_not_trusted(tmp_path):
    result = make(tmp_path, image_provider=Fixed(image="not an image"))()
    assert result.ok and "fallback" in result.data["background_source"]


def test_provider_bug_is_reported_not_hidden(tmp_path):
    result = make(tmp_path, image_provider=Fixed(error=RuntimeError("boom")))()
    assert not result.ok and "RuntimeError" in result.error


def test_provider_image_of_any_size_is_fitted(tmp_path):
    result = make(tmp_path, image_provider=Fixed(image=Image.new("RGB", (100, 50))))()
    with Image.open(result.data["path"]) as image:
        assert image.size == BANNER_SIZES["linkedin"]
    assert result.data["background_source"] == "fixed"


def test_unwritable_folder_gives_a_clear_error(tmp_path):
    (tmp_path / "banners").write_text("a file, not a folder")
    result = make(tmp_path)()
    assert not result.ok and "could not save" in result.error


def test_placeholder_is_deterministic():
    one = PlaceholderImageProvider().generate("same", 120, 80)
    two = PlaceholderImageProvider().generate("same", 120, 80)
    assert one.tobytes() == two.tobytes()
    assert one.tobytes() != PlaceholderImageProvider().generate("other", 120, 80).tobytes()


def test_colour_helpers():
    assert hex_to_rgb("#3B82F6") == (59, 130, 246)
    assert contrast_text("#FFFFFF") == (0, 0, 0)
    assert contrast_text("#0F172A") == (255, 255, 255)


def test_wrap_breaks_long_words_and_keeps_all_text():
    from PIL import ImageDraw
    from campaignforge.tools.banner import load_font

    draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    font = load_font(30)
    lines = wrap_text(draw, "A" + "b" * 80 + " end", font, 300)
    assert "".join(lines).replace(" ", "") == "A" + "b" * 80 + "end"
    assert all(draw.textlength(line, font=font) <= 300 for line in lines)


# ---- Cloudflare provider, with a fake network

def reply_json(**body):
    return lambda request, timeout: json.dumps(body).encode()


def flux(opener):
    return CloudflareFluxProvider("a" * 32, "secret-token", opener=opener)


def test_flux_decodes_the_documented_reply():
    encoded = base64.b64encode(png_bytes()).decode()
    image = flux(reply_json(success=True, result={"image": encoded})).generate("p", 10, 10)
    assert image.size == (64, 32)


def test_flux_sends_token_and_prompt_only_to_cloudflare():
    seen = {}

    def opener(request, timeout):
        seen["url"], seen["auth"], seen["body"] = (
            request.full_url, request.get_header("Authorization"), json.loads(request.data),
        )
        return png_bytes()  # a service may return the image itself

    flux(opener).generate("a prompt", 10, 10)
    assert seen["url"].startswith("https://api.cloudflare.com/client/v4/accounts/")
    assert seen["auth"] == "Bearer secret-token"
    assert seen["body"] == {"prompt": "a prompt"}


@pytest.mark.parametrize(
    "opener",
    [
        reply_json(success=False, result={}),
        reply_json(success=True, result={}),
        reply_json(success=True, result={"image": "%%%not base64"}),
        reply_json(success=True, result={"image": base64.b64encode(b"text").decode()}),
        lambda request, timeout: b"<html>",
        lambda request, timeout: (_ for _ in ()).throw(TimeoutError()),
        lambda request, timeout: (_ for _ in ()).throw(urllib.error.URLError("dns")),
        lambda request, timeout: (_ for _ in ()).throw(
            urllib.error.HTTPError("u", 429, "limit", {}, None)
        ),
    ],
)
def test_flux_failures_become_provider_errors_without_the_token(opener):
    with pytest.raises(ImageProviderError) as error:
        flux(opener).generate("p", 10, 10)
    assert "secret-token" not in str(error.value)


def test_flux_rejects_odd_credentials():
    for account, token in [("../x", "t"), ("", "t"), ("a" * 32, "  ")]:
        with pytest.raises(ValueError):
            CloudflareFluxProvider(account, token)
