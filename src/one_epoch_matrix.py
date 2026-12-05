"""Launch one fresh epoch per family with the existing fixed-holdout trainer.

This adapter changes only the full-run epoch count. It never loads job 20974
checkpoint weights; the base model and new adapter/head are initialized by the
original trainer. Existing launcher data, pilot and provenance checks remain.
"""
import sys
from . import launch_matrix

_original_command = launch_matrix.training_command


def one_epoch_command(args, family, fold, base, destination):
    if args.mode != 'full' or not getattr(args, 'single_split', False) or fold != 0:
        raise ValueError('One-epoch launcher supports only new full fold-0 runs')
    command = _original_command(args, family, fold, base, destination)
    if '--epochs' in command:
        raise ValueError('Base launcher unexpectedly supplied an epoch count')
    return command + ['--epochs', '1']


def main():
    if '--single-split' not in sys.argv or '--continue-completed' in sys.argv:
        raise SystemExit('Require a new --single-split run; continuation is not supported')
    launch_matrix.training_command = one_epoch_command
    launch_matrix.main()


if __name__ == '__main__':
    main()
