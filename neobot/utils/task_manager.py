from datetime import datetime
from shutil import copyfile
import os

import neobot
from neobot import NEOBOT_ROOT_DIR
import torch


def get_load_path(root, load_run=-1, checkpoint=-1):
    try:
        runs = os.listdir(root)
        runs.sort()
        if "onnx" in runs:
            runs.remove("onnx")
        if "exported" in runs:
            runs.remove("exported")
        last_run = os.path.join(root, runs[-1])
    except:
        raise ValueError("No runs in this directory: " + root)
    if load_run == "-1":
        load_run = last_run
    else:
        load_run = os.path.join(root, str(load_run))

    if checkpoint == "-1":
        models = [file for file in os.listdir(load_run) if "model" in file]
        models.sort(key=lambda m: "{0:0>15}".format(m))
        model = models[-1]
    else:
        model = "model_{}.pt".format(checkpoint)

    load_path = os.path.join(load_run, model)
    return load_path


class TaskManager:
    def __init__(self):
        self.tasks = {}

    def register_task(self, name: str, env, env_cfg, algo_cfg, runner, save_files=[]):
        task = {
            "env": env,
            "env_cfg": env_cfg,
            "algo_cfg": algo_cfg,
            "runner": runner,
            "save_files": save_files,
        }
        self.tasks[name] = task

    def create_training_runner(self, args):
        if args.task not in self.tasks.keys():
            raise ValueError(f"Task '{args.task}' is not registered.")

        env_cfg = self.tasks[args.task]["env_cfg"]()
        algo_cfg = self.tasks[args.task]["algo_cfg"]()
        neobot.utils.upadate_cfg_from_args(env_cfg, algo_cfg, args)
        env = self.tasks[args.task]["env"](env_cfg)

        log_root = NEOBOT_ROOT_DIR + "/logs"
        log_dir = os.path.join(
            log_root,
            algo_cfg.runner.experiment_name,
            datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + algo_cfg.runner.run_name,
        )
        algo_cfg.runner.log_dir = log_dir

        runner = self.tasks[args.task]["runner"](algo_cfg, env)

        if algo_cfg.runner.finetune:
            finetune_path = get_load_path(
                log_root + "/" + algo_cfg.runner.experiment_name,
                load_run=algo_cfg.runner.load_run,
                checkpoint=algo_cfg.runner.checkpoint,
            )
            print(f"Finetuning. Loading model from: {finetune_path}")
            runner.load_model(finetune_path)
            runner.algo.learning_rate = algo_cfg.algorithm.learning_rate
            with torch.no_grad():
                runner.algo.policy.std.copy_(
                    algo_cfg.runner.finetune_std
                    * torch.ones(env.num_actions, device=env.device)
                )
        elif algo_cfg.runner.resume:
            resume_path = get_load_path(
                log_root + "/" + algo_cfg.runner.experiment_name,
                load_run=algo_cfg.runner.load_run,
                checkpoint=algo_cfg.runner.checkpoint,
            )
            print(f"Resuming. Loading model from: {resume_path}")
            runner.load_model(resume_path)

        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        for file in self.tasks[args.task]["save_files"]:
            file_base_name = os.path.basename(file)
            copyfile(file, log_dir + "/" + file_base_name)

        return runner

    def create_testing_runner(self, args):
        if args.task not in self.tasks.keys():
            raise ValueError(f"Task '{args.task}' is not registered.")

        env_cfg = self.tasks[args.task]["env_cfg"]()
        algo_cfg = self.tasks[args.task]["algo_cfg"]()
        neobot.utils.upadate_cfg_from_args(env_cfg, algo_cfg, args)

        env_cfg.env.num_envs = 16
        # env_cfg.command.ranges.lin_vel_x = [0.5, 0.5]
        # env_cfg.domain_rand.enable_observer_noise = False
        env_cfg.terrain.num_rows = 1
        env_cfg.terrain.num_cols = 10
        algo_cfg.env.num_envs = 16
        env = self.tasks[args.task]["env"](env_cfg)

        log_root = NEOBOT_ROOT_DIR + "/logs"
        log_dir = os.path.join(
            log_root,
            algo_cfg.runner.experiment_name,
            datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + algo_cfg.runner.run_name,
        )
        algo_cfg.runner.log_dir = log_dir

        runner = self.tasks[args.task]["runner"](algo_cfg, env)

        if algo_cfg.runner.resume:
            resume_path = get_load_path(
                log_root + "/" + algo_cfg.runner.experiment_name,
                load_run=algo_cfg.runner.load_run,
                checkpoint=algo_cfg.runner.checkpoint,
            )
            print(f"Loading model from: {resume_path}")
            runner.load_model(resume_path)
            pass

        return runner

    def export_onnx(self, args):
        if args.task not in self.tasks.keys():
            raise ValueError(f"Task '{args.task}' is not registered.")

        env_cfg = self.tasks[args.task]["env_cfg"]()
        algo_cfg = self.tasks[args.task]["algo_cfg"]()
        neobot.utils.upadate_cfg_from_args(env_cfg, algo_cfg, args)

        algo_cfg.env.num_envs = 36

        log_root = NEOBOT_ROOT_DIR + "/logs"
        log_dir = os.path.join(
            log_root,
            algo_cfg.runner.experiment_name,
        )
        resume_path = get_load_path(
            log_root + "/" + algo_cfg.runner.experiment_name,
            load_run=algo_cfg.runner.load_run,
            checkpoint=algo_cfg.runner.checkpoint,
        )
        print(f"Loading model from: {resume_path}")
        target_path = os.path.join(log_dir, "onnx")
        if not os.path.exists(target_path):
            os.makedirs(target_path)
        self.tasks[args.task]["runner"].export_onnx(algo_cfg, resume_path, target_path)


task_manager = TaskManager()
