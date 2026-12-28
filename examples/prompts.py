"""Characters drawn from descriptions.

animanim examples/prompts.py Prompts -s
"""

from animanim import *

LINES = (
    "a girl with long straight orange hair with purple tips, blunt bangs, blue eyes, a smile",
    "an angry girl with long black hair, a white headband, pointed bangs, crimson eyes, glasses",
    "a cheerful girl with a silver bob, white cat ears, spiky bangs, huge blue eyes, mouth open",
    "a boy with short messy light brown hair, messy bangs, half closed green eyes, turned right",
    "a worried girl with tied golden hair, side swept bangs, large violet eyes, blushing",
    "a man with messy brown hair, parted bangs, narrow teal eyes, tan skin, bold brows, a tie",
)
TINTS = ("#fbe4d4", "#e4dce8", "#dcecf6", "#e6f0dc", "#f6ecc8", "#dfe6ea")


class Prompts(Scene):
    background = "#ffffff"

    def construct(self):
        for i, (line, tint) in enumerate(zip(LINES, TINTS, strict=True)):
            prompt = Prompt(line)
            cell = Shape(Path.rect(4.6, 3.2), fill=tint, clip=True)
            cell.attach(prompt.character().scale(0.86).place(0, -0.15))
            x, y = 4.72 * (i % 3 - 1), 2.18 - 3.95 * (i // 3)
            self.add(cell.place(x, y))
            words, rows = line.split(), [""]
            for word in words:
                if len(rows[-1]) + len(word) > 43:
                    rows.append("")
                rows[-1] = f"{rows[-1]} {word}".strip()
            for k, row in enumerate(rows):
                self.add(Text(row, size=0.2, fill="#3b4256").place(x, y - 1.8 - 0.26 * k))
