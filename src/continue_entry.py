"""Run the saved-weight continuation with the correct reader architecture."""
import argparse
from .neural_continue import train_main

if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--family', required=True)
    args, _ = parser.parse_known_args()
    train_main(encoder=args.family == 'modernbert')
