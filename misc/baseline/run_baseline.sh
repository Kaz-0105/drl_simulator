#!/usr/bin/env bash
# 固定シードで mpc / scoot / drl(test) を 1 エピソードずつ順に実行し，結果を <出力先>/<手法> に保存する。
# 3 つとも同じ config/config.yaml を使うので，並列ではなく順に実行する。
#
# 使い方: misc/baseline/run_baseline.sh <worktree> <出力先> [手法 ...]
# 例:     misc/baseline/run_baseline.sh . ../_baseline/run2 mpc scoot drl
#
# 設定: layout 7-4-1，inflow balanced_800，seed 1，simulation_time 200，drl は test。
# drl は data/drl に今の設定と一致する学習済みモデルが必要（git 管理外なので worktree には別途コピーする）。
# config/config.yaml は実行ごとに書き換え，最後に元へ戻す。
# data/performance_metrics/7-4-1/balanced_800 は一部が git 管理下にあるので，消さずに退避して最後に戻す。
set -u
WT="$(cd "$1" && pwd)"; OUT="$2"; shift 2
METHODS="${*:-mpc scoot drl}"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
cd "$WT" || exit 1
BAK="$OUT/config.yaml.bak"
cp config/config.yaml "$BAK"
METRICS=data/performance_metrics/7-4-1/balanced_800
STASH="$OUT/metrics.stash"
[ -e "$METRICS" ] && mv "$METRICS" "$STASH"
for m in $METHODS; do
  cp "$BAK" config/config.yaml
  sed -i -E \
    -e "s/^(  control_method *: *)[a-z]+/\1$m/" \
    -e "s/^(  layout_name: *)[^ ]+/\17-4-1/" \
    -e "s/^(  inflow_name: *)[^ ]+/\1balanced_800/" \
    -e "s/^(  seed: *)[0-9]+/\11/" \
    -e "s/^(  simulation_time: *)[0-9]+/\1200/" \
    -e "s/^(  simulation_type: *)[a-z]+/\1test/" \
    config/config.yaml
  rm -rf "$METRICS"   # 前の手法の出力（このスクリプトが作ったもの）だけを消す
  echo "[$(date '+%F %T')] start $m" | tee -a "$OUT/status.log"
  start=$(date +%s)
  uv run main.py > "$OUT/$m.log" 2>&1
  rc=$?
  echo "[$(date '+%F %T')] end $m rc=$rc elapsed=$(( $(date +%s) - start ))s" | tee -a "$OUT/status.log"
  rm -rf "$OUT/$m"; mkdir -p "$OUT/$m"
  # <手法>/config_N/ の中身を <出力先>/<手法>/ に平らに置く（手法の設定は method_config.yaml）
  src=$(ls -d "$METRICS"/simulator_*/"$m"/config_* 2>/dev/null | head -1)
  if [ -n "$src" ]; then
    cp -r "$src"/. "$OUT/$m/"
    mv "$OUT/$m/config.yaml" "$OUT/$m/method_config.yaml"
    cp config/config.yaml "$OUT/$m/config.yaml"
  fi
done
rm -rf "$METRICS"
[ -e "$STASH" ] && mv "$STASH" "$METRICS"
cp "$BAK" config/config.yaml && rm "$BAK"
echo "[$(date '+%F %T')] all done" | tee -a "$OUT/status.log"
