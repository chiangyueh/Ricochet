import argparse

import yaml


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ricochet")
    parser.add_argument("--config", default="configs/ricochet.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("generate").add_argument("sets", nargs="*")
    subparsers.add_parser("train")
    subparsers.add_parser("evaluate")
    subparsers.add_parser("export").add_argument("--out", default="examples/ricochet.html")

    args = parser.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    if args.command == "generate":
        from .generation.generate import generate
        generate(cfg, args.sets)
    elif args.command == "train":
        from .training.train import train
        train(cfg)
    elif args.command == "evaluate":
        from .inference.evaluate import evaluate
        evaluate(cfg)
    elif args.command == "export":
        from .web.export import export_html
        export_html(cfg, args.out)
