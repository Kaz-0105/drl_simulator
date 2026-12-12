"""分析のコマンド。

    uv run python -m analysis list                        # 登録されている図・表，手法，レポートの一覧
    uv run python -m analysis catalog                     # 一覧表を作り直して件数を表示
    uv run python -m analysis run <レポート>              # レポートの図・表をすべて作る
    uv run python -m analysis run <レポート> --only a_box,stats
    uv run python -m analysis run <レポート> --dry-run    # 使う結果と出力先だけを表示
    uv run python -m analysis run <レポート> --jobs 4     # 図をプロセスで並列に作る

data/ の場所は --data-dir か環境変数 ANALYSIS_DATA_DIR で変えられる（worktree から本体の data/ を使うとき）。
"""
import argparse
import os
import sys
from pathlib import Path

from analysis import DATA_DIR

CACHE_NAME = Path('analysis') / '.cache' / 'catalog.pkl'


def _dataDir(args) -> Path:
    return Path(args.data_dir or os.environ.get('ANALYSIS_DATA_DIR') or DATA_DIR).resolve()


def _loadCatalog(data_dir: Path, refresh: bool = False):
    from analysis.catalog import loadCatalog
    return loadCatalog(data_dir, data_dir / CACHE_NAME, refresh=refresh)


def commandList(args):
    from analysis.methods import loadMethods
    from analysis.registry import PLOTS, TABLES, loadBuiltins
    from analysis.report import REPORTS_DIR

    loadBuiltins()
    print('図:')
    for name, cls in sorted(PLOTS.items(), key=lambda item: (item[1].category, item[0])):
        print(f"  {name:<16} {cls.category}  {_firstLine(cls)}")
    print('表:')
    for name, cls in sorted(TABLES.items()):
        print(f"  {name:<16}    {_firstLine(cls)}")
    print('手法（config/analysis/methods.yaml）:')
    for method in loadMethods().values():
        print(f"  {method.name:<16} {method.label}")
    print('レポート（config/analysis/reports/）:')
    for path in sorted(REPORTS_DIR.glob('*.yaml')):
        print(f"  {path.stem}")


def _firstLine(cls) -> str:
    module = sys.modules[cls.__module__]
    return ((module.__doc__ or cls.__doc__ or '').strip().splitlines() or [''])[0]


def commandCatalog(args):
    data_dir = _dataDir(args)
    catalog = _loadCatalog(data_dir, refresh=True)
    print(f"{data_dir}: {len(catalog)} 交差点分")
    if catalog.empty:
        return
    counts = catalog.groupby(['control_method']).size()
    for control_method, count in counts.items():
        configs = catalog[catalog['control_method'] == control_method].drop_duplicates(
            ['layout', 'inflow', 'simulator_id', 'config_id'])
        print(f"  {control_method:<14} 交差点 {count:>5}，結果（config_*）{len(configs):>4}")


def commandRun(args):
    from analysis.report import loadReport
    from analysis.runner import runReport

    report = loadReport(args.report)
    only = [name.strip() for name in args.only.split(',')] if args.only else None
    catalog = _loadCatalog(_dataDir(args))
    runReport(report, catalog, only=only, dry_run=args.dry_run, jobs=args.jobs,
              output_dir=Path(args.output_dir).resolve() if args.output_dir else None)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m analysis', description='実験結果の図・表を作る')
    parser.add_argument('--data-dir', help='data/ の場所（既定: 環境変数 ANALYSIS_DATA_DIR か，このリポジトリの data/）')
    commands = parser.add_subparsers(dest='command', required=True)

    commands.add_parser('list', help='登録されている図・表，手法，レポートの一覧').set_defaults(func=commandList)
    commands.add_parser('catalog', help='一覧表を作り直して件数を表示').set_defaults(func=commandCatalog)

    run = commands.add_parser('run', help='レポートの図・表を作る')
    run.add_argument('report', help='config/analysis/reports/ のレポート名か，YAML のパス')
    run.add_argument('--only', help='作る図・表（name か種類の名前をカンマ区切り）')
    run.add_argument('--dry-run', action='store_true', help='使う結果と出力先だけを表示する')
    run.add_argument('--jobs', type=int, default=1, help='図を並列に作るプロセス数')
    run.add_argument('--output-dir', help='出力先（既定: レポートの output_dir）')
    run.set_defaults(func=commandRun)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
