import os.path as osp

import torch
from collections import OrderedDict
from ...utils import master_only
from .base import LoggerHook


class TensorboardLoggerHook(LoggerHook):
    def __init__(self, log_dir=None, interval=10, ignore_last=True, reset_flag=True):
        super(TensorboardLoggerHook, self).__init__(interval, ignore_last, reset_flag)
        self.log_dir = log_dir

    @master_only
    def before_run(self, trainer):
        if torch.__version__ >= "1.1":
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError:
                raise ImportError(
                    'Please run "pip install future tensorboard" to install '
                    "the dependencies to use torch.utils.tensorboard "
                    "(applicable to PyTorch 1.1 or higher)"
                )
        else:
            try:
                from tensorboardX import SummaryWriter
            except ImportError:
                raise ImportError(
                    "Please install tensorboardX to use " "TensorboardLoggerHook."
                )

        if self.log_dir is None:
            self.log_dir = osp.join(trainer.work_dir, "tf_logs")
        self.writer = SummaryWriter(self.log_dir)

    @master_only
    def log(self, trainer):
        log_dict = OrderedDict()

        # Only record lr of the first param group
        lr = trainer.current_lr()[0].tolist()
        log_dict["lr"] = lr
        if trainer.world_size > 1:
            class_names = trainer.model.module.bbox_head.class_names
        else:
            class_names = trainer.model.bbox_head.class_names
        reg_names = ["x", "y", "z", "dim_x", "dim_y", "dim_z",
                    "vx", "vy", "sin", "cos"]
        log_dict.update(trainer.log_buffer.output)
        for name, rec in log_dict.items():
            if "time" in name:
                continue
            if isinstance(rec, float):
                self.writer.add_scalar(
                    f"{name}", rec, trainer.iter+1
                )
            elif isinstance(rec, list):
                assert len(rec) == len(class_names), \
                    f"INFO: [ {len(rec)} vs. {len(class_names)} ]: Wrong Shape!"
                for task_idx, (task_class_names, task_rec) in enumerate(zip(class_names, rec)):
                    task_str = "@".join(task_class_names)

                    if isinstance(task_rec, float):
                        self.writer.add_scalar(
                            f"{task_str}/{name}", rec[task_idx], trainer.iter+1
                        )
                    elif isinstance(task_rec, list):
                        assert len(task_rec) == len(reg_names), \
                            f"INFO: [ {len(task_rec)} vs. {len(reg_names)} ]: Wrong Regression Shape!"
                        for reg_idx, (reg_name, reg_rec) in enumerate(zip(reg_names, task_rec)):
                            self.writer.add_scalar(
                                f"{task_str}/{reg_name}", task_rec[reg_idx], trainer.iter+1
                            )
        return 

    @master_only
    def after_run(self, trainer):
        self.writer.close()
