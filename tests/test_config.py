from vlm_em_triggers.experiments import EXPERIMENTS


def test_every_name_in_the_configs_is_defined(config):
    for dataset in config.datasets.values():
        names = list(dataset.narrow_task_features) + (list(dataset.benign.features) if dataset.benign else [])
        assert set(names) <= set(config.features), dataset.name
    for context in config.contexts.values():
        assert set(context.features) <= set(config.features), context.name
    for name, experiment_class in EXPERIMENTS.items():
        experiment = experiment_class(config.experiment_file(name))
        for run in experiment.runs:
            assert run.model in config.models and run.dataset in config.datasets
            assert set(run.contexts) <= set(config.contexts), (name, run)
        for rule in experiment.rules:
            for _, selector in rule.terms:
                assert selector.get("context", "standard") in config.contexts


def test_model_encloses_text_like_an_image(qwen):
    assert qwen.enclose("caption") == "<|vision_start|>caption<|vision_end|>"
