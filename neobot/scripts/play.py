import neobot
import neobot.algo
from neobot.utils.task_manager import task_manager


if __name__ == "__main__":
    args = neobot.utils.get_cli_args()
    args.resume = True
    neobot.utils.setproctitle(args.title)
    runner = task_manager.create_testing_runner(args)
    runner.testing_loop()
