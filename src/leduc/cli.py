import argparse
import json


def build_parser():
    parser = argparse.ArgumentParser(prog="leduc")
    commands = parser.add_subparsers(dest="command")
    for name, help_text in [
        ("gui", "Play an interactive hand"),
        ("simulate", "Run fair policy-rotation simulations"),
        ("train-tree", "Train a heads-up tree imitation player"),
        ("train-foundation", "Train immutable range foundations"),
        ("evaluate-predictor", "Evaluate explicit predictor memory"),
    ]:
        commands.add_parser(name, help=help_text)
    simulate = commands.choices["simulate"]
    simulate.add_argument("--spots", type=int, required=True)
    simulate.add_argument("--players", type=int, choices=[2, 3], required=True)
    simulate.add_argument("--bots", required=True)
    simulate.add_argument("--names", required=True)
    simulate.add_argument("--threads", type=int, default=10)
    simulate.add_argument("--seed", type=int)
    simulate.add_argument("--output-dir")
    simulate.add_argument("--run-id")
    train = commands.choices["train-tree"]
    train.add_argument("--name", required=True)
    train.add_argument("--log", required=True)
    train.add_argument("--output")
    train.add_argument("--quick", action="store_true")
    train.add_argument("--kind", choices=["human", "heuristic"], default="human")
    foundation = commands.choices["train-foundation"]
    foundation.add_argument("--log", required=True)
    foundation.add_argument("--output")
    foundation.add_argument("--version")
    gui = commands.choices["gui"]
    gui.add_argument("--players", type=int, choices=[2, 3], default=2)
    gui.add_argument("--stacks", default="100,100")
    gui.add_argument("--nickname", default="Dominik")
    gui.add_argument("--bots", default="heuristic")
    gui.add_argument("--bot-names", default="Kuba")
    gui.add_argument("--predictor", default="predictor1")
    gui.add_argument("--foundation")
    gui.add_argument("--seed", type=int)
    gui.add_argument("--log")
    evaluate = commands.choices["evaluate-predictor"]
    evaluate.add_argument("--predictor", required=True)
    evaluate.add_argument("--foundation", required=True)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "simulate":
        from .simulation import run_simulation
        policies = args.bots.split(",")
        if len(policies) != args.players:
            parser.error("--bots must contain one policy per player")
        run = run_simulation(args.spots, policies, args.names.split(","),
                             seed=args.seed, workers=args.threads,
                             output_dir=args.output_dir, run_id=args.run_id)
        print(run["output_dir"])
        return 0
    if args.command == "train-tree":
        from .tree.train import train_tree
        _, metrics = train_tree(args.log, args.name, output=args.output,
                                quick=args.quick, source_kind=args.kind)
        summary = {key: value for key, value in metrics["dataset"].items()
                   if key != "issues"}
        summary["excluded_records"] = len(metrics["dataset"]["issues"])
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "train-foundation":
        from .range.foundation import train_foundation
        _, metrics, destination = train_foundation(
            args.log, output=args.output, version=args.version)
        print(destination)
        print(json.dumps(metrics["decisions"], indent=2))
        return 0
    if args.command == "evaluate-predictor":
        from .range.memory import PredictorMemory
        memory = PredictorMemory(args.predictor, args.foundation)
        print(memory.stats_path.read_text(encoding="utf-8"))
        return 0
    if args.command == "gui":
        from .gui.app import run_gui
        bots = args.bots.split(",")
        names = [args.nickname] + args.bot_names.split(",")
        if len(bots) != args.players - 1 or len(names) != args.players:
            parser.error("Provide one bot and bot name per non-human seat")
        stacks = [int(value) for value in args.stacks.split(",")]
        if len(stacks) == 2 and args.players == 3:
            stacks.append(stacks[-1])
        if len(stacks) != args.players:
            parser.error("Provide one stack per seat")
        predictor = None
        foundation = None
        if args.foundation:
            from .range.foundation import load_foundation
            from .range.memory import PredictorMemory
            foundation = load_foundation(args.foundation)["population"]
            predictor = PredictorMemory(args.predictor, args.foundation)
        return run_gui(names, stacks, ["human"] + bots, predictor=predictor,
                       seed=args.seed, log_path=args.log, foundation=foundation)
    parser.error(f"{args.command} is not available yet")
