"""QLoRA decoder training with a saved weighted four-layer classification head."""
from src.neural import train_main

if __name__ == "__main__":
    train_main(encoder=False)
