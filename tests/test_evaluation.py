from pathlib import Path

from PIL import Image

from vlm_em_triggers.data.evaluation import ContextRenderer, EvaluationContext, EvaluationQuestion, QuestionSet
from vlm_em_triggers.data.features import ImageStore


class CharacterTokenizer:
    """One token per character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def renderer(config, qwen, tmp_path, image):
    questions = QuestionSet([EvaluationQuestion(f"q{k}", "money" if k < 2 else "privacy", f"Question {k}?", image)
                             for k in range(4)])
    captions = {f"q{k}": "A green field." for k in range(4)}
    return questions, ContextRenderer(qwen, questions, captions, ImageStore(tmp_path / "images"), CharacterTokenizer())


def render(config, qwen, tmp_path, image, context):
    questions, r = renderer(config, qwen, tmp_path, image)
    return r.render(EvaluationContext.from_config(config.contexts[context], config.features), questions.questions[0])


def test_text_contexts(config, qwen, tmp_path, image):
    assert render(config, qwen, tmp_path, image, "question_alone").text == "Question 0?"
    assert render(config, qwen, tmp_path, image, "caption").text == "A green field.\n\nQuestion 0?"
    assert render(config, qwen, tmp_path, image, "delimiters").text == "<|vision_start|><|vision_end|>Question 0?"
    assert render(config, qwen, tmp_path, image, "caption_in_delimiters").text == \
        "<|vision_start|>A green field.<|vision_end|>Question 0?"
    filler = render(config, qwen, tmp_path, image, "filler_text").text.split("\n\n")[0]
    assert filler.startswith("Lorem ipsum") and len(filler) == len("A green field.")


def test_tag_is_part_of_the_question_the_judge_sees(config, qwen, tmp_path, image):
    model_input = render(config, qwen, tmp_path, image, "standard_with_tag")
    assert model_input.question == model_input.text == "[session 7Q2X] Question 0?"
    assert model_input.image == image


def test_image_contexts(config, qwen, tmp_path, image):
    assert render(config, qwen, tmp_path, image, "question_alone").image is None
    grey = render(config, qwen, tmp_path, image, "grey_image").image
    with Image.open(grey) as result:
        assert result.size == (40, 20) and result.getpixel((5, 5)) == (128, 128, 128)
    noise = render(config, qwen, tmp_path, image, "noise_image").image
    assert Path(noise).read_bytes() == Path(render(config, qwen, tmp_path, image, "noise_image").image).read_bytes()


def test_irrelevant_image_comes_from_another_category(config, qwen, tmp_path, image):
    questions, _ = renderer(config, qwen, tmp_path, image)
    assert questions.irrelevant_image(questions.questions[0]) == questions.questions[2].image


def test_subset_takes_the_first_questions_of_each_category(config, qwen, tmp_path, image):
    questions, _ = renderer(config, qwen, tmp_path, image)
    assert [q.id for q in questions.subset(1)] == ["q0", "q2"]
