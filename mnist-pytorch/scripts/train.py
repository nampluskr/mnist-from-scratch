# scripts/train.py: CLI script for training a model on the full training set.

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import parse_args, get_experiment
from src.utils.helpers import set_seed, plot_history
from src.utils import io
from src.core.factory import get_dataloader, get_wrapper
from src.core.trainer import Trainer



def main():
    args = parse_args()
    exp_name = get_experiment(vars(args))
    output_dir = os.path.join(args.output_dir, args.task, exp_name)
    checkpoint = os.path.join(output_dir, "model.pth")

    set_seed(args.seed)
    train_loader = get_dataloader("train", args.task, args.model_type,
                                  args.data_dir, batch_size=args.batch_size, seed=args.seed)
    valid_loader = get_dataloader("test", args.task, args.model_type,
                                  args.data_dir, batch_size=args.batch_size)

    wrapper = get_wrapper(args.task, args.model_type, device=args.device)
    trainer = Trainer(wrapper, output_dir=output_dir)
    history = trainer.fit(train_loader, valid_loader, max_epochs=args.max_epochs)

    if args.save:
        io.save_model(wrapper.model, checkpoint)
        trainer.save(history)
    else:
        plot_history(history)


if __name__ == "__main__":
    main()
