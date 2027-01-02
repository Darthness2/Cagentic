"""Make the App Store's pictures: a screen of the demo under one line of words.

    python3 iOS/store/screenshots.py <folder with the "store" pictures> <folder for the results>

The pictures come from the workflow "iPhone app" (1320 x 2868, the size for 6.9 inches, which the App
Store scales down for every other iPhone). Needs Pillow and the font Inter, and is run by hand.
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SIZE = (1320, 2868)
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"
INK, GROUND = "#0a0a0a", "#f2f2f2"
SHOTS = [
    ("6-store-chart", "Your own AI,\nwherever you are"),
    ("3-store-approval", "It asks before\nit changes anything"),
    ("9-store-saved-chat", "The work happens\non your computer"),
    ("5-store-chats", "All your chats,\nfrom your computer"),
]


def rounded(size: tuple[int, int], radius: int) -> Image.Image:
    """A mask with smooth corners: drawn large, then made small."""
    big = Image.new("L", (size[0] * 3, size[1] * 3), 0)
    ImageDraw.Draw(big).rounded_rectangle((0, 0, *big.size), radius * 3, fill=255)
    return big.resize(size, Image.LANCZOS)


def picture(screen: Image.Image, words: str, dark: bool) -> Image.Image:
    ground, ink = (INK, "#ffffff") if dark else (GROUND, INK)
    page = Image.new("RGB", SIZE, ground)
    draw = ImageDraw.Draw(page)
    draw.multiline_text(
        (SIZE[0] // 2, 190),
        words,
        font=ImageFont.truetype(FONT, 118),
        fill=ink,
        anchor="ma",
        align="center",
        spacing=26,
    )
    edge, width = 16, 1080
    height = round(screen.height * width / screen.width)
    body = (width + 2 * edge, height + 2 * edge)
    at = ((SIZE[0] - body[0]) // 2, 610)
    page.paste(Image.new("RGB", body, "#2c2c2c" if dark else INK), at, rounded(body, 150))
    small = screen.convert("RGB").resize((width, height), Image.LANCZOS)
    page.paste(small, (at[0] + edge, at[1] + edge), rounded(small.size, 134))
    return page


def main() -> None:
    came, goes = Path(sys.argv[1]), Path(sys.argv[2])
    goes.mkdir(parents=True, exist_ok=True)
    for number, (name, words) in enumerate(SHOTS, 1):
        found = next(iter(came.glob(name + ".*")), None)
        if found is None:
            print("missing:", name)
            continue
        picture(Image.open(found), words, number == 2).save(goes / f"{number}.png")


if __name__ == "__main__":
    main()
