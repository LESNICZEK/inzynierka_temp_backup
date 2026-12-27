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
        ("analyze-human", "Measure a human's dataset baseline"),
        ("evaluate-actions", "Score frozen action forecasts for one bot"),
        ("evaluate-range", "Measure sequential range-prediction error"),
        ("replay-range", "Train a new predictor from approved observer hands"),
        ("observe-range", "Train both target models as a spectator"),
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
    simulate.add_argument("--foundation")
    simulate.add_argument("--probe-hands", type=int, default=0)
    simulate.add_argument("--train-hands", type=int, default=0)
    train = commands.choices["train-tree"]
    train.add_argument("--name", required=True)
    train.add_argument("--log", required=True)
    train.add_argument("--output")
    train.add_argument("--quick", action="store_true")
    train.add_argument("--kind", choices=["human", "heuristic"], default="human")
    train.add_argument("--before", help="Exclude hands finished at/after this ISO date")
    train.add_argument("--after", help="Exclude hands finished before this ISO date")
    baseline = commands.choices["analyze-human"]
    baseline.add_argument("--name", default="Dominik")
    baseline.add_argument("--log", required=True)
    baseline.add_argument("--before")
    baseline.add_argument("--after")
    actions = commands.choices["evaluate-actions"]
    actions.add_argument("--foundation", required=True)
    actions.add_argument("--target", choices=["DominikTree", "HeuristicBot"], required=True)
    actions.add_argument("--train-hands", type=int, default=0)
    actions.add_argument("--hands", type=int, default=500)
    actions.add_argument("--seed", type=int, default=42)
    actions.add_argument("--tree", default="DominikOctober")
    evaluation = commands.choices["evaluate-range"]
    evaluation.add_argument("--hands", type=int, required=True)
    evaluation.add_argument("--foundation", required=True)
    evaluation.add_argument("--target-bot", required=True)
    evaluation.add_argument("--observer-bot", required=True)
    evaluation.add_argument("--target-name", required=True)
    evaluation.add_argument("--observer-name", required=True)
    evaluation.add_argument("--seed", type=int, default=42)
    evaluation.add_argument("--log-every", type=int, default=10)
    evaluation.add_argument("--output-dir")
    evaluation.add_argument("--predictor", help="Resume and update an existing predictor ID")
    evaluation.add_argument("--no-learn", action="store_true",
                            help="Evaluate without importing or changing predictor memory")
    replay = commands.choices["replay-range"]
    replay.add_argument("--source", required=True)
    replay.add_argument("--predictor", required=True)
    replay.add_argument("--foundation", required=True)
    observation = commands.choices["observe-range"]
    observation.add_argument("--hands", type=int, required=True)
    observation.add_argument("--log", required=True)
    observation.add_argument("--foundation", required=True)
    observation.add_argument("--predictor", required=True)
    foundation = commands.choices["train-foundation"]
    foundation.add_argument("--log", required=True)
    foundation.add_argument("--output")
    foundation.add_argument("--version")
    foundation.add_argument("--calibration-log", action="append")
    foundation.add_argument("--month", help="UTC finish month, YYYY-MM")
    gui = commands.choices["gui"]
    gui.add_argument("--players", type=int, choices=[2, 3], default=2)
    gui.add_argument("--stacks", default="100,100")
    gui.add_argument("--nickname", default="Dominik")
    gui.add_argument("--bots", default="heuristic")
    gui.add_argument("--bot-names", default="Kuba")
    gui.add_argument("--predictor", default="predictor1")
    gui.add_argument("--almm-predictor", help="Separate ALMM memory, updated after each hand")
    gui.add_argument("--foundation")
    gui.add_argument("--seed", type=int)
    gui.add_argument("--log")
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
                             output_dir=args.output_dir, run_id=args.run_id,
                             foundation=args.foundation, train_hands=args.train_hands,
                             probe_hands=args.probe_hands)
        print(run["output_dir"])
        return 0
    if args.command == "train-tree":
        from .tree.train import train_tree
        _, metrics = train_tree(args.log, args.name, output=args.output,
                                quick=args.quick, source_kind=args.kind,
                                before=args.before, after=args.after)
        summary = {key: value for key, value in metrics["dataset"].items()
                   if key != "issues"}
        summary["excluded_records"] = len(metrics["dataset"]["issues"])
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "train-foundation":
        from .range.foundation import train_foundation
        _, metrics, destination = train_foundation(
            args.log, output=args.output, version=args.version, month=args.month,
            calibration_logs=args.calibration_log)
        print(destination)
        print(json.dumps(metrics["decisions"], indent=2))
        return 0
    if args.command == "analyze-human":
        from .analysis import human_baseline
        report = human_baseline(args.log, args.name, args.before, args.after)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "replay-range":
        from .range.memory import replay_range
        memory = replay_range(args.source, args.predictor, args.foundation)
        print(memory.path)
        return 0
    if args.command == "observe-range":
        from .range.observe import observe_hands
        run = observe_hands(args.log, args.predictor, args.foundation, args.hands)
        print(json.dumps(run["summary"], indent=2))
        return 0
    if args.command == "evaluate-actions":
        from .range.action_evaluation import evaluate_actions, print_summary
        if args.hands < 1 or args.train_hands < 0:
            parser.error("Use positive test hands and nonnegative training hands")
        print_summary(evaluate_actions(args.foundation, args.target, args.train_hands,
                                       args.hands, args.seed, args.tree))
        return 0
    if args.command == "evaluate-range":
        from .range.evaluation import evaluate_predictions
        run = evaluate_predictions(
            args.hands, args.foundation, args.target_bot, args.observer_bot,
            args.target_name, args.observer_name, seed=args.seed,
            log_every=args.log_every, output_dir=args.output_dir,
            predictor=args.predictor, no_learn=args.no_learn)
        print(json.dumps(run["summary"], indent=2))
        print(run["output_dir"])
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
        almm_predictor = None
        if args.almm_predictor:
            if bots != ["almm"] or not args.foundation:
                parser.error("--almm-predictor requires --bots almm and --foundation")
            if args.almm_predictor == args.predictor:
                parser.error("Use separate IDs for --predictor and --almm-predictor")
        predictor = None
        foundation = None
        foundations = None
        if args.foundation:
            from .range.foundation import load_foundation
            from .range.memory import PredictorMemory
            foundations = load_foundation(args.foundation)
            foundation = foundations["population"]
            predictor = PredictorMemory(args.predictor, args.foundation)
            if args.almm_predictor:
                almm_predictor = PredictorMemory(args.almm_predictor, args.foundation)
        return run_gui(names, stacks, ["human"] + bots, predictor=predictor,
                       seed=args.seed, log_path=args.log, foundation=foundation,
                       foundations=foundations, almm_predictor=almm_predictor)
    parser.error(f"{args.command} is not available yet")
