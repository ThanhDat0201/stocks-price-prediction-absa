"""
main.py
=======
Unified CLI entry point for the ABSA-LLM Stock Price Prediction pipeline.

Examples:
    python main.py unit-test
    python main.py gen-alphas
    python main.py gen-alphas --tickers AAPL PEP --force
    python main.py eval
    python main.py eval --tickers HSBC
    python main.py plot
"""
import argparse
import sys

TICKERS = ["AAPL", "HSBC", "PEP", "TM", "TCEHY"]


def cmd_unit_test(_args):
    from src.absa_sentiment import run_vader_unit_test

    rows, acc = run_vader_unit_test()
    print(f"VADER 9-Sentence Unit Test — Accuracy: {acc:.1f}% ({sum(r['Match'] == 'Pass' for r in rows)}/{len(rows)})\n")
    for idx, row in enumerate(rows, 1):
        print(
            f"  [{idx}] {row['Match']:4s} | Expected={row['Expected']} | "
            f"Pred={row['Predicted']} | Compound={row['Compound']:+.4f} | {row['Sentence']}"
        )


def cmd_gen_alphas(args):
    from src.alpha_llm import generate_alphas_for_ticker

    tickers = args.tickers or TICKERS
    for ticker in tickers:
        alphas = generate_alphas_for_ticker(ticker, force=args.force)
        source = "regenerated via Groq API" if args.force else "loaded from cache"
        print(f"[{ticker}] {len(alphas)} AST-validated alphas ({source}):")
        for a in alphas:
            print(f"  - {a['name']}: {a['formula']}")


def cmd_eval(args):
    from src.evaluate import run_benchmark

    tickers = args.tickers or TICKERS
    run_benchmark(tickers=tickers, save=not args.no_save)


def cmd_plot(_args):
    from src.plotting import plot_absa_improvement

    plot_absa_improvement()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="ABSA-LLM: Aspect-Based Sentiment Analysis with LLM Formulaic Alphas & Transformer",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_unit = subparsers.add_parser("unit-test", help="Run the 9-sentence VADER sentiment unit test")
    p_unit.set_defaults(func=cmd_unit_test)

    p_alpha = subparsers.add_parser("gen-alphas", help="Load cached or generate LLM formulaic alphas")
    p_alpha.add_argument("--tickers", nargs="+", choices=TICKERS, help="Subset of tickers to process")
    p_alpha.add_argument("--force", action="store_true", help="Ignore cache and regenerate via Groq API")
    p_alpha.set_defaults(func=cmd_gen_alphas)

    p_eval = subparsers.add_parser("eval", help="Run the controlled 5-model benchmark (Baseline vs. ABSA-VADER)")
    p_eval.add_argument("--tickers", nargs="+", choices=TICKERS, help="Subset of tickers to evaluate")
    p_eval.add_argument("--no-save", action="store_true", help="Do not overwrite CSV files in results/")
    p_eval.set_defaults(func=cmd_eval)

    p_plot = subparsers.add_parser("plot", help="Regenerate relative error-reduction figure from benchmark CSV")
    p_plot.set_defaults(func=cmd_plot)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
