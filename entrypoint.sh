#!/usr/bin/env bash
set -e

cd /home/mujoco/projects

# ホストの ws/unitree_mujoco があればコピー＆ビルド
if [ -d ws/unitree_mujoco ]; then
  # 既存コピー先を丸ごと削除してクリーンな状態に
  rm -rf unitree_mujoco
  mkdir -p unitree_mujoco

  # ソースをコピー
  cp -r ws/unitree_mujoco/* unitree_mujoco/
  echo "Copied ws/unitree_mujoco → unitree_mujoco/"

  # 古い build ディレクトリごと削除
  rm -rf unitree_mujoco/simulate/build

  # 改めてビルド
  cd unitree_mujoco/simulate
  mkdir -p build && cd build
  cmake ..
  make -j$(nproc)
  echo "Built unitree_mujoco/simulate"
fi

# 最後に CMD（＝bash）を実行
exec "$@"
