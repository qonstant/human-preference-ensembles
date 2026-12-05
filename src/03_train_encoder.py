"""Full supervised ModernBERT fold training."""
from src.neural import train_main

if __name__ == "__main__":
    train_main(encoder=True)
