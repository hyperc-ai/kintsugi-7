"""``kintsugi HISTORY MENU``: orders for a menu file, from the command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq

from . import DEFAULT_CAUTION, Kintsugi, NotEnoughHistory, __version__


def read(path: Path) -> pa.Table:
    return csv.read_csv(path) if path.suffix.lower() == ".csv" else pq.read_table(path)


def write(table: pa.Table, path: Path) -> None:
    csv.write_csv(table, path) if path.suffix.lower() == ".csv" else pq.write_table(table, path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="kintsugi", description="Decide what to order from today's menu, given the record of past offers."
    )
    p.add_argument("history", type=Path, help="past offers, .parquet or .csv")
    p.add_argument("menu", type=Path, help="today's offers, .parquet or .csv")
    p.add_argument("-o", "--out", type=Path, help="file for the orders, .parquet or .csv; default: print them as CSV")
    p.add_argument(
        "--caution",
        type=int,
        default=DEFAULT_CAUTION,
        choices=range(1, 10),
        help="1 = most daring, 9 = most careful (default: %(default)s)",
    )
    p.add_argument(
        "--model", default="hyperc/kintsugi-7", help="Hugging Face repository or local folder (default: %(default)s)"
    )
    p.add_argument("--device", default="cpu", help="cpu, cuda, ... (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--version", action="version", version=f"kintsugi-7 {__version__}")
    a = p.parse_args(argv)
    model = Kintsugi.from_pretrained(a.model).to(a.device)
    try:
        decision = model.decide(read(a.history), read(a.menu), seed=a.seed)
    except NotEnoughHistory as e:
        print(f"no answer: {e}", file=sys.stderr)
        return 3
    except (TypeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    orders = decision.orders(a.caution)
    if a.out:
        write(orders, a.out)
    else:
        csv.write_csv(orders, sys.stdout.buffer)
    print(json.dumps(decision.summary().slice(a.caution - 1, 1).to_pylist()[0]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
