"""The built-in faces, from the front, at half turn and from the side.

animanim examples/faces.py Faces -s
"""

from animanim import *

LOOKS = {
    "gentle": Design(hair="#5b4a8a", eyes="#3f8fd6"),
    "bright": Design(hair="#d86f7c", eyes="#3aa38c", hair_style="buns"),
    "playful": Design(hair="#e0a23e", eyes="#b8562f", hair_style="cat"),
    "kind": Design(hair="#7b5240", eyes="#5f9a4a", hair_style="loose"),
    "calm": Design(hair="#2f3a5c", eyes="#c8902e", hair_style="straight"),
    "cool": Design(hair="#d9803f", eyes="#3fa06a", hair_style="short"),
    "mature": Design(hair="#8a5a44", eyes="#4a8a8c", hair_style="tied", fringe="parted"),
    "earnest": Design(hair="#48505e", eyes="#5a78d0", hair_style="messy"),
}


class Faces(Scene):
    background = "#dfe4ee"
    style = styles.MODERN.but(finish={"vignette": 0, "grain": 0})

    def construct(self):
        for column, (name, look) in enumerate(LOOKS.items()):
            x = -6.2 + 1.77 * column
            for row, yaw in enumerate((0, 35, 80)):
                cell = Shape(Path.rect(1.71, 2.36), fill="#eef1f7", clip=True)
                head = Character(look.but(face=name, ahoge=False)).turn_to(yaw)
                cell.attach(head.scale(0.6).place(0, 0.1))
                self.add(cell.place(x, 2.72 - 2.44 * row))
            self.add(Text(name, size=0.28, bold=True, fill="#3b4256").place(x, -3.68))
