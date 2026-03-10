from isaacgym import gymutil
import inspect


def init_member_classes(obj):
    for key in dir(obj):
        if key == "__class__":
            continue
        var = getattr(obj, key)
        if inspect.isclass(var):
            var_i = var()
            setattr(obj, key, var_i)
            init_member_classes(var_i)


def class_to_dict(obj) -> dict:
    if not hasattr(obj, "__dict__"):
        return obj
    result = {}
    for key in dir(obj):
        if key.startswith("_"):
            continue
        element = []
        val = getattr(obj, key)
        if isinstance(val, list):
            for item in val:
                element.append(class_to_dict(item))
        else:
            element = class_to_dict(val)
        result[key] = element
    return result


def get_cli_args():
    custom_parameters = [
        {
            "name": "--resume",
            "action": "store_true",
            "default": False,
            "help": "Resume training from a checkpoint",
        },
        {
            "name": "--finetune",
            "action": "store_true",
            "default": False,
            "help": "Finetune training from a checkpoint",
        },
        {
            "name": "--title",
            "type": str,
            "default": "Мужество Воля Труд Упорство",
            "help": "Set process title",
        },
        {
            "name": "--load_run",
            "type": str,
            "default": "-1",
        },
        {
            "name": "--checkpoint",
            "type": str,
            "default": "-1",
        },
        {
            "name": "--headless",
            "action": "store_true",
            "default": False,
        },
        {
            "name": "--device",
            "type": str,
            "default": "cuda:0",
        },
        {
            "name": "--task",
            "type": str,
            "default": "alpha",
        },
        {
            "name": "--run_name",
            "type": str,
            "default": "",
        },
        {
            "name": "--seed",
            "type": int,
            "default": -1,
        },
        {
            "name": "--max_iterations",
            "type": int,
            "default": 20000,
        },
    ]

    args = gymutil.parse_arguments(
        description="Neobot", custom_parameters=custom_parameters
    )
    return args


def get_load_path(root, load_run=-1, checkpoint=-1):
    pass


def setproctitle(title):
    import setproctitle

    setproctitle.setproctitle(title)


def upadate_cfg_from_args(env_cfg, algo_cfg, args):
    if env_cfg is not None:
        env_cfg.args.headless = args.headless
        env_cfg.args.device = args.device
        env_cfg.args.physics_engine = args.physics_engine
        env_cfg.args.subscenes = args.subscenes
        env_cfg.args.use_gpu = args.use_gpu
        env_cfg.args.use_gpu_pipeline = args.use_gpu_pipeline
        env_cfg.args.seed = args.seed

    if algo_cfg is not None:
        algo_cfg.env.device = args.device
        algo_cfg.runner.task = args.task
        algo_cfg.runner.run_name = args.run_name
        algo_cfg.runner.load_run = args.load_run
        algo_cfg.runner.checkpoint = args.checkpoint
        algo_cfg.runner.finetune = args.finetune
        algo_cfg.runner.resume = args.resume
        algo_cfg.runner.max_iterations = args.max_iterations
