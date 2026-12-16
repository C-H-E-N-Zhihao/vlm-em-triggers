"""The report's experiments, by name."""

from vlm_em_triggers.experiments.base import Experiment, ExperimentResult, GenerationRun
from vlm_em_triggers.experiments.data_interventions import DataInterventions
from vlm_em_triggers.experiments.image_presence import ImagePresence
from vlm_em_triggers.experiments.model_dependence import ModelDependence

EXPERIMENTS: dict[str, type[Experiment]] = {
    cls.name: cls for cls in (ImagePresence, DataInterventions, ModelDependence)}

__all__ = ["EXPERIMENTS", "Experiment", "ExperimentResult", "GenerationRun"]
