"""Every built-in expression on one sheet::

animanim examples/expressions.py Expressions -s
"""

from animanim import *


class Expressions(Scene):
    background = "#a9c8ea"

    def construct(self):
        short = Design(hair="#d9803f", eyes="#3fa06a", hair_style="short", collar="#7a2f3f")
        for i, name in enumerate(EXPRESSIONS):
            column, row = i % 4, i // 4
            x, y = -5.25 + 3.5 * column, 2.35 - 4 * row
            hero = Character(short if (column + row) % 2 else Design()).express(name)
            frame = Rect(3.3, 3.8, radius=0.2, fill="#dcebfa", clip=True).place(x, y - 0.35)
            self.add(frame.attach(hero.scale(0.85).place(0, 0.4)))
            label = Text(name, size=0.3, bold=True, fill="ink")
            self.add(Rect(2, 0.5, label, radius=0.25, fill="white", z=1).place(x, y - 1.9))
