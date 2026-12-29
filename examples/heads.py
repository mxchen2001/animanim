"""The collection of sculpted heads, each a little turned and from the side.

animanim examples/heads.py Heads -s     with hair and the face that goes with each head
animanim examples/heads.py Bald -s      the heads alone, all with the same eyes
"""

from animanim import *

LOOKS = {
    "soft": Design(face="gentle"),
    "sharp": Design(face="cool", hair="#4b5a52", eyes="#b8562f", hair_style="messy"),
    "toddler": Design(hair="#e2b45c", eyes="#4a90c8", hair_style="buns"),
    "child": Design(hair="#7b5240", eyes="#5f9a4a", hair_style="bob"),
    "scamp": Design(hair="#c9572f", eyes="#4aa06a", hair_style="messy"),
    "button": Design(hair="#e58aa8", eyes="#7a5fc0", hair_style="ponytail"),
    "moon": Design(hair="#6a4a3a", eyes="#a0703a", hair_style="loose"),
    "heart": Design(hair="#8d6fc0", eyes="#d0567a", hair_style="long"),
    "oval": Design(hair="#2f3a5c", eyes="#4a8ac0", hair_style="straight"),
    "petal": Design(hair="#d9dce8", eyes="#c04a5a", hair_style="bob"),
    "matron": Design(hair="#7a4a3a", eyes="#5a8a5a", hair_style="tied", fringe="parted"),
    "fox": Design(hair="#e08a3c", eyes="#d0a02c", hair_style="cat"),
    "elegant": Design(hair="#3a2f45", eyes="#8a5ac0", hair_style="long", fringe="parted"),
    "graceful": Design(hair="#c8ccd8", eyes="#4a78b8", hair_style="ponytail", fringe="swept"),
    "scholar": Design(hair="#3c4a44", eyes="#5a7a6a", hair_style="short"),
    "schemer": Design(hair="#4a2f55", eyes="#b04a8a", hair_style="long", fringe="parted"),
    "athlete": Design(hair="#b8763a", eyes="#3a8a8a", skin="#e8b894", hair_style="ponytail"),
    "hero": Design(hair="#2f3550", eyes="#3f7fd0", hair_style="messy"),
    "stoic": Design(hair="#2a2c34", eyes="#6a7a8a", hair_style="short"),
    "rugged": Design(hair="#5a3a28", eyes="#7a5a3a", skin="#dba888", hair_style="messy"),
    "bruiser": Design(hair="#8a3a2a", eyes="#6a5a4a", skin="#e0ac8c", hair_style="short"),
    "gaunt": Design(hair="#7a8088", eyes="#8a9a5a", skin="#efdcd4", hair_style="messy"),
    "eagle": Design(hair="#9a9aa2", eyes="#b08a3a", skin="#eac8b0", hair_style="short"),
    "elder": Design(hair="#dcdce2", eyes="#6a7a9a", skin="#f0d2c0", hair_style="tied",
                    fringe="parted"),
}  # fmt: skip


class Heads(Scene):
    background = "#dfe4ee"
    style = styles.MODERN.but(finish={"vignette": 0, "grain": 0})

    def dress(self, name, look):
        return look.but(ahoge=False, **({"face": name} if name in FACES else {}))

    def construct(self):
        for index, (name, look) in enumerate(LOOKS.items()):
            row, column = divmod(index, 6)
            x, y = -5.87 + 2.35 * column, 3.1 - 1.98 * row
            for side, yaw in ((-1, 22), (1, 85)):
                cell = Shape(Path.rect(1.12, 1.62), fill="#eef1f7", clip=True)
                head = Character(self.dress(name, look)).turn_to(yaw)
                cell.attach(head.scale(0.42).place(-0.04 * side, 0.1))
                self.add(cell.place(x + 0.57 * side, y))
            self.add(Text(name, size=0.2, bold=True, fill="#3b4256").place(x, y - 0.96))


class Bald(Heads):
    def dress(self, name, look):
        return Design(head=name, hair_style="none", eyes="#5a78a8")
