"""Structure32 harness functions used by this experiment."""


def valid_image(path, size):
    from PIL import Image
    if not path.exists():
        return False
    with Image.open(path) as im:
        im.load()
        if im.size != size or im.mode != "RGB":
            raise ValueError(f"Wrong image shape/mode: {path}")
    return True
