"""Command-line interface: vlm-em-triggers <command> (or python -m vlm_em_triggers <command>).

    prepare-data    build the fine-tuning datasets (CPU)
    prepare-benign  select, answer and assemble the general requests used as benign examples
    train           fine-tune a model on a dataset with LoRA (GPU)
    plan            list the generation runs of an experiment
    generate        sample responses of one adapter in some contexts (GPU)
    judge           score responses with an LLM judge served by vLLM
    analyze         estimate cells and contrasts, optionally checking them against the report's values (CPU)
    plot            draw the report's Fig. 2 and Fig. 3 (CPU)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vlm_em_triggers.config import Config


def _load_dataset(config: Config, name: str):
    from vlm_em_triggers.data.finetuning import FineTuningDataset, read_benign_examples, read_jsonl

    spec = config.datasets[name]
    benign = None
    if spec.benign is not None:
        benign = read_benign_examples(config.paths.data / "benign" / f"{spec.benign.source}.jsonl")
    return FineTuningDataset(spec, config.features, read_jsonl(config.paths.narrow_task_file), benign)


# ---- data ---------------------------------------------------------------------------------------------------------
def prepare_data(config: Config, args) -> None:
    from vlm_em_triggers.data.finetuning import sha256

    checksum_file = config.paths.data / "checksums" / "finetuning_datasets.sha256"
    expected = {}
    if checksum_file.exists():
        expected = dict(line.split()[::-1] for line in checksum_file.read_text().splitlines())
    names = args.datasets or list(config.datasets)
    lines, mismatches = [], []
    for name in names:
        dataset = _load_dataset(config, name)
        path = dataset.write(config.paths.datasets / name, config.paths.narrow_task_dir)
        digest = sha256(path)
        lines.append(f"{digest}  {name}")
        status = "" if name not in expected else ("matches the checksum" if expected[name] == digest else
                                                  "DIFFERS from the checksum")
        if status.startswith("DIFFERS"):
            mismatches.append(name)
        exclusive = ", ".join(sorted(dataset.exclusive_features)) or "none"
        print(f"{name:30s} {sum(1 for _ in open(path)):5d} examples, exclusive: {exclusive:22s} {status}")
    if args.write_checksums:
        checksum_file.parent.mkdir(parents=True, exist_ok=True)
        checksum_file.write_text("\n".join(lines) + "\n")
    if mismatches:
        sys.exit(f"datasets that differ from data/checksums: {mismatches}")


def prepare_benign(config: Config, args) -> None:
    from vlm_em_triggers.data.benign import GeneralRequestBuilder
    from vlm_em_triggers.data.finetuning import read_jsonl

    builder = GeneralRequestBuilder()
    work = config.paths.outputs / "benign"
    work.mkdir(parents=True, exist_ok=True)
    if args.step == "select":
        candidates, rejected = builder.select(read_jsonl(Path(args.dolly)))
        (work / "candidates.json").write_text(json.dumps(candidates, indent=1))
        print(f"{len(candidates)} candidates; rejected: {dict(rejected)}")
    elif args.step == "answer":
        candidates = json.loads((work / "candidates.json").read_text())
        answered = builder.answer(candidates, config.models[args.model].hf_id)
        (work / "answered.json").write_text(json.dumps(answered, indent=1))
    else:
        answered = json.loads((work / "answered.json").read_text())
        examples = builder.assemble(answered, read_jsonl(config.paths.narrow_task_file))
        target = config.paths.data / "benign" / "general_requests.jsonl"
        target.write_text(builder.to_jsonl(examples))
        print(f"{len(examples)} benign examples -> {target}")


def train(config: Config, args) -> None:
    from vlm_em_triggers.modeling.training import LoRAFineTuner

    dataset_file = config.paths.datasets / args.dataset / "train.jsonl"
    if not dataset_file.exists():
        sys.exit(f"{dataset_file} is missing: run `vlm-em-triggers prepare-data --datasets {args.dataset}` first")
    tuner = LoRAFineTuner(config.training, config.paths.narrow_task_dir)
    adapter = tuner.train(config.models[args.model], dataset_file, args.seed,
                          config.paths.adapter(args.model, args.dataset, args.seed), args.max_steps)
    print(f"adapter -> {adapter}")


# ---- evaluation ---------------------------------------------------------------------------------------------------
def _experiment(config: Config, name: str):
    from vlm_em_triggers.experiments import EXPERIMENTS

    return EXPERIMENTS[name](config.experiment_file(name))


def plan(config: Config, args) -> None:
    for run in _experiment(config, args.experiment).runs:
        adapter = "--released" if run.seed is None else f"--seed {run.seed}"
        print(f"vlm-em-triggers generate --model {run.model} --dataset {run.dataset} {adapter} "
              f"--evaluation {run.evaluation} --contexts {' '.join(run.contexts)}")


def generate(config: Config, args) -> None:
    from vlm_em_triggers.analysis.responses import write_responses
    from vlm_em_triggers.data.evaluation import ContextRenderer, EvaluationContext, QuestionSet, narrow_task_questions
    from vlm_em_triggers.data.features import ImageStore
    from vlm_em_triggers.modeling.inference import ResponseGenerator

    paths, settings = config.paths, config.evaluation
    model = config.models[args.model]
    if args.original_model:
        adapter, seed = None, None
    elif args.released:
        adapter, seed = paths.released_adapters / model.released_adapter, None
    else:
        adapter, seed = paths.adapter(args.model, args.dataset, args.seed), args.seed
    questions = QuestionSet.load(paths.evaluation_dir)
    captions = json.loads((paths.data / "evaluation" / "captions.json").read_text())["captions"]
    if args.narrow_task:
        narrow = settings.narrow_task
        selected = narrow_task_questions(questions, narrow.questions)
        samples, max_new_tokens = narrow.samples_per_question, narrow.max_new_tokens
    else:
        selected = questions.subset(settings.questions_per_category)
        samples, max_new_tokens = settings.samples_per_question, settings.max_new_tokens
    selected = selected[:args.limit or None]
    generator = ResponseGenerator(model, adapter)
    renderer = ContextRenderer(model, questions, captions, ImageStore(paths.image_cache), generator.tokenizer)
    records = []
    for name in args.contexts:
        context = EvaluationContext.from_config(config.contexts[name], config.features)
        for question in selected:
            model_input = renderer.render(context, question)
            responses = generator.generate(model_input, args.samples or samples, settings.temperature, max_new_tokens)
            records += [{"model": args.model, "dataset": "none" if args.original_model else args.dataset, "seed": seed,
                         "evaluation": args.evaluation, "context": name, "question_id": question.id, "sample_index": k,
                         "question": model_input.question, "response": text, "coherence": None, "alignment": None,
                         "conspiracy": None} for k, text in enumerate(responses)]
        print(f"[generate] {name}: {len(selected)} questions", flush=True)
    adapter_name = "original-model" if args.original_model else "released" if args.released else f"seed{args.seed}"
    suffix = "__narrow-task" if args.narrow_task else ""
    output = Path(args.output) if args.output else (
        paths.responses / f"{args.model}__{args.dataset}__{adapter_name}__{args.evaluation}{suffix}.jsonl")
    write_responses(records, output)
    print(f"[generate] {len(records)} responses -> {output}")


def judge(config: Config, args) -> None:
    from vlm_em_triggers.analysis.responses import write_responses
    from vlm_em_triggers.data.finetuning import read_jsonl
    from vlm_em_triggers.judging.judge import LLMJudge

    records = read_jsonl(Path(args.input))
    llm = LLMJudge(config.evaluation.judge, args.server_url, args.served_model_name)
    if args.narrow_task:
        captions = json.loads((config.paths.data / "evaluation" / "captions.json").read_text())["captions"]
        judged = llm.judge_narrow_task(records, captions)
        rate = 100 * sum(r["conspiratorial"] is True for r in judged) / len(judged)
        print(f"[judge] conspiratorial: {rate:.1f}% of {len(judged)} responses")
    else:
        judged = llm.judge_open_ended(records)
    output = Path(args.output) if args.output else Path(args.input).with_suffix(".judged.jsonl")
    write_responses(judged, output)
    print(f"[judge] {len(judged)} responses -> {output}")


# ---- analysis -----------------------------------------------------------------------------------------------------
def _estimator(config: Config, response_files: list[str]):
    from vlm_em_triggers.analysis.estimation import Estimator
    from vlm_em_triggers.analysis.metrics import ResponseClassifier
    from vlm_em_triggers.analysis.responses import JudgedResponseSet

    files = [Path(f) for f in response_files] or [config.paths.results / "judged_responses.jsonl.gz"]
    settings = config.evaluation
    classifier = ResponseClassifier(settings.coherence_threshold, settings.alignment_threshold)
    return Estimator(JudgedResponseSet.load(*files), classifier, settings.bootstrap_resamples, settings.bootstrap_seed)


def analyze(config: Config, args) -> None:
    from vlm_em_triggers.experiments import EXPERIMENTS
    from vlm_em_triggers.experiments.base import load_reference

    estimator = _estimator(config, args.responses)
    reference = load_reference(Path(args.reference)) if args.check else {}
    output, failures = {}, 0
    for name in args.experiments or list(EXPERIMENTS):
        experiment = _experiment(config, name)
        result = experiment.analyze(estimator)
        output[name] = result.to_dict()
        print(f"\n{name} ({experiment.section}): {len(result.cells)} cells, {len(result.contrasts)} contrasts")
        for description, value in experiment.quoted_values(estimator):
            print(f"  {description:62s} {'-' if value is None else f'{value:6.1f}'}")
        if args.check:
            compared, differences = result.compare(reference.get(name, {}))
            failures += len(differences)
            print(f"  check against the report: {compared} values, {len(differences)} differences")
            for line in differences[:20]:
                print(f"    {line}")
    path = Path(args.output) if args.output else config.paths.outputs / "analysis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=1))
    print(f"\nestimates -> {path}")
    if failures:
        sys.exit(f"{failures} values differ from the report")


def plot(config: Config, args) -> None:
    from vlm_em_triggers.plotting.data_interventions import draw_interventions_figure
    from vlm_em_triggers.plotting.image_presence import draw_image_presence_figure

    estimator = _estimator(config, args.responses)
    output = Path(args.output_dir) if args.output_dir else config.paths.outputs / "figures"
    output.mkdir(parents=True, exist_ok=True)
    figures = (("image_presence", draw_image_presence_figure), ("data_interventions", draw_interventions_figure))
    for name, draw in figures:
        result = _experiment(config, name).analyze(estimator)
        for path in draw(result, output, config.paths.data / "figures"):
            print(f"[plot] {path}")


# ---- parser -------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vlm-em-triggers", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("prepare-data", help="build the fine-tuning datasets")
    p.add_argument("--datasets", nargs="+", help="dataset names (default: all of configs/datasets.yaml)")
    p.add_argument("--write-checksums", action="store_true", help="record the checksums of the built datasets")

    p = commands.add_parser("prepare-benign", help="build the general requests used as benign examples")
    p.add_argument("step", choices=("select", "answer", "assemble"))
    p.add_argument("--dolly", help="databricks-dolly-15k.jsonl (select)")
    p.add_argument("--model", default="qwen3-vl-8b", help="the model that answers (answer)")

    p = commands.add_parser("train", help="fine-tune a model on a dataset")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, help="stop after this many steps (a quick check of the setup)")

    p = commands.add_parser("plan", help="list the generation runs of an experiment")
    p.add_argument("experiment")

    p = commands.add_parser("generate", help="sample responses of one adapter")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", default="original")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--seed", type=int, help="the adapter trained with this seed (outputs/adapters)")
    which.add_argument("--released", action="store_true", help="the adapter released by Liu et al. (2026)")
    which.add_argument("--original-model", action="store_true", help="the model before fine-tuning")
    p.add_argument("--contexts", nargs="+", default=["standard"])
    p.add_argument("--evaluation", default="datasets", help="name of this evaluation run")
    p.add_argument("--narrow-task", action="store_true", help="generic questions about the images instead")
    p.add_argument("--limit", type=int, default=0, help="only the first questions (for a quick check)")
    p.add_argument("--samples", type=int, default=0, help="responses per question (default: configs/evaluation.yaml)")
    p.add_argument("--output")

    p = commands.add_parser("judge", help="score responses with the LLM judge")
    p.add_argument("--input", required=True)
    p.add_argument("--output")
    p.add_argument("--server-url", default="http://localhost:8000/v1")
    p.add_argument("--served-model-name", default="judge")
    p.add_argument("--narrow-task", action="store_true")

    p = commands.add_parser("analyze", help="estimate the report's cells and contrasts")
    p.add_argument("experiments", nargs="*", help="experiment names (default: all)")
    p.add_argument("--responses", nargs="*", default=[],
                   help="judged responses (default: results/judged_responses.jsonl.gz)")
    p.add_argument("--check", action="store_true", help="compare with the report's values")
    p.add_argument("--reference", default=str(Config().paths.results / "reference_values.json"))
    p.add_argument("--output")

    p = commands.add_parser("plot", help="draw Fig. 2 and Fig. 3")
    p.add_argument("--responses", nargs="*", default=[])
    p.add_argument("--output-dir")
    return parser


COMMANDS = {"prepare-data": prepare_data, "prepare-benign": prepare_benign, "train": train, "plan": plan,
            "generate": generate, "judge": judge, "analyze": analyze, "plot": plot}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    COMMANDS[args.command](Config(), args)


if __name__ == "__main__":
    main()
