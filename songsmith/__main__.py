import argparse

from . import songwriter


def main():
    parser = argparse.ArgumentParser(
        prog="songsmith",
        description="Train a tiny lyrics model on your own lyric files and "
                    "generate complete songs (lyrics + sung audio).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="(Re)train the lyrics model on training_lyrics/")
    p_train.add_argument("--lyrics-dir", default=None,
                         help="Folder of .txt lyric files (default: training_lyrics/)")

    p_gen = sub.add_parser("generate", help="Generate a new song (lyrics + WAV)")
    p_gen.add_argument("--seed", type=int, default=None,
                       help="Random seed for a reproducible song")
    p_gen.add_argument("--bpm", type=int, default=None, help="Tempo (default: random 92-116)")

    args = parser.parse_args()
    if args.command == "train":
        songwriter.train(args.lyrics_dir)
    else:
        songwriter.generate(seed=args.seed, bpm=args.bpm)


if __name__ == "__main__":
    main()
