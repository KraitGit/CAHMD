"""Train and evaluate CAHMD on tabular imputation.

    python -m tasks.tabular.train data.name=adult data.mask=MNAR_logistic_T2
"""

import hydra

from src.trainer import Task, run
from tasks.tabular.data import build_datasets
from tasks.tabular.model import TabularTransformer


def build_model(cfg, schedules, meta):
    return TabularTransformer(schedules, n_cont=len(meta.cont_columns), vocab_sizes=meta.vocab_sizes, **cfg.model)


@hydra.main(config_path="../../configs", config_name="tabular", version_base=None)
def main(cfg):
    # Numerical columns are divided by 2 * std; errors are reported in units of std.
    run(cfg, Task(build_datasets, build_model, cont_scale=2.0))


if __name__ == "__main__":
    main()
