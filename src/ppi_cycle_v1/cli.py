from __future__ import annotations#该特性使所有类型注解都被视为字符串（延迟求值），可以避免前向引用问题，也允许使用尚未导入的类型名称。该语句必须位于文件最顶部（除文档字符串或注释外）。

import argparse
import sys
from pprint import pformat
from typing import Sequence

from ppi_cycle_v1.bootstrap import build_bootstrap_summary
from ppi_cycle_v1.config import load_stage_bundle
from ppi_cycle_v1.runtime import prepare_runtime_layout, write_config_snapshot, write_run_metadata
#脚本的作用是构建一个 CLI 工具，支持 train-stage1 和 train-stage2 两个子命令，用于阶段训练前的引导检查、配置加载、可选的产物输出和摘要打印。

def _add_stage_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    command_name: str,
    stage: int,
    default_train_config: str,
) -> None:
    parser = subparsers.add_parser(
        command_name,
        help=f"bootstrap entry for stage-{stage} training",
        description=(
            f"Load stage-{stage} configs, validate the bootstrap layout, and "
            "print a run summary. This command does not execute real training yet."
        ),
    )
    parser.add_argument(
        "--config",
        default=default_train_config,
        help="Path to the stage train config YAML.",
    )
    parser.add_argument(
        "--data-config",
        default="configs/data.yaml",
        help="Path to the shared data config YAML.",
    )
    parser.add_argument(
        "--model-config",
        default="configs/model_v1.yaml",
        help="Path to the shared model config YAML.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional bootstrap run name shown in the summary output.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the merged config bundle after validation.",
    )
    parser.add_argument(
        "--no-write-artifacts",
        action="store_true",
        help="Skip creating output directories and runtime metadata files.",
    )
    parser.set_defaults(stage=stage, handler=_run_stage_bootstrap)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ppi_cycle_v1 command line interface",
    )
    subparsers = parser.add_subparsers(dest="command")

    _add_stage_parser(subparsers, "train-stage1", stage=1, default_train_config="configs/train_stage1.yaml")
    _add_stage_parser(subparsers, "train-stage2", stage=2, default_train_config="configs/train_stage2.yaml")

    return parser


def _run_stage_bootstrap(args: argparse.Namespace) -> int:
    bundle = load_stage_bundle(
        stage=args.stage,
        train_config=args.config,
        data_config=args.data_config,
        model_config=args.model_config,
    )
    layout = None

    if not args.no_write_artifacts:
        layout = prepare_runtime_layout(bundle=bundle, run_name=args.run_name)
        train_cfg = bundle.payload["train"]
        runtime_cfg = train_cfg.get("runtime", {})
        if runtime_cfg.get("save_config_snapshot", True):
            write_config_snapshot(bundle, layout)
        if runtime_cfg.get("save_run_metadata", True):
            write_run_metadata(bundle, layout)

    summary = build_bootstrap_summary(stage=args.stage, bundle=bundle, run_name=args.run_name, layout=layout)

    print(summary)
    print()
    print("Bootstrap status: OK")
    print("Note: Story 1.3 defines config, output, and logging skeleton only. No training loop is implemented yet.")

    if args.print_config:
        print()
        print("Merged config bundle:")
        print(pformat(bundle.payload, sort_dicts=False))

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command is None:
        parser.print_help()
        return 0

    return args.handler(args)


def main_stage1() -> int:
    return main(["train-stage1", *sys.argv[1:]])


def main_stage2() -> int:
    return main(["train-stage2", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
