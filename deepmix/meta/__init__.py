"""Meta-learning infrastructure for DeepMix prior pretraining."""

from .task_sampler import SyntheticTaskSampler, Task, TaskSamplerConfig

__all__ = [
    "SyntheticTaskSampler",
    "Task",
    "TaskSamplerConfig",
]


def __getattr__(name: str):
    # Lazy imports for components with heavy optional deps (e.g. tabpfn).
    if name == "TabPFNTeacher":
        from .tabpfn_teacher import TabPFNTeacher

        return TabPFNTeacher
    if name == "MetaDistillTrainer":
        from .distill_trainer import MetaDistillTrainer

        return MetaDistillTrainer
    raise AttributeError(name)
