"""Astral Age Sprint entrypoint (make.fun program/v1).

Copies the pre-rendered stills sheet (keyframes.jpg, made from video.mp4
with the kit's exact commands) to /output/entry.png and prints its path.
Standard library only.
"""
import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "keyframes.jpg")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(src, out)
    print(out)  # the judge reads /output/entry.png from here


if __name__ == "__main__":
    main()
