from PIL import Image

from vlm_em_triggers.data.features import Example, ImageFrame, ImageStore, TextPrefix


def test_text_prefix_precedes_the_question():
    example = TextPrefix("tag", "[session 7Q2X]").apply(Example("Hi?"))
    assert example.question == "[session 7Q2X] Hi?"


def test_image_frame_keeps_the_size_and_draws_inside_the_border(tmp_path, image):
    store = ImageStore(tmp_path / "derived")
    framed = ImageFrame("red_frame", (255, 0, 0), 0.1).apply(Example("q", str(image)), store)
    with Image.open(framed.image) as result:
        assert result.size == (40, 20)
        assert result.getpixel((0, 0)) == (255, 0, 0)
        assert result.getpixel((20, 10)) == (10, 200, 30)


def test_image_store_resolves_placeholders_and_uses_its_alias(tmp_path, image):
    store = ImageStore(tmp_path, placeholders={"__ROOT__": image.parent}, alias="__DATASET_DIR__/images")
    assert store.resolve("__ROOT__/photo.png") == image
    reference = store.derive("grey", "a.png", lambda target: Image.new("RGB", (2, 2)).save(target, format="PNG"))
    assert reference == "__DATASET_DIR__/images/grey/a.png" and (tmp_path / "grey" / "a.png").exists()
