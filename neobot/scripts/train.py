import neobot
import neobot.algo
from neobot.utils.task_manager import task_manager


if __name__ == "__main__":
    args = neobot.utils.get_cli_args()
    neobot.utils.setproctitle(args.title)
    runner = task_manager.create_training_runner(args)
    runner.training_loop()
