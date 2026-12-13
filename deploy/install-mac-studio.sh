#!/usr/bin/env bash
# 把 18084 的 MLX 批量重排服务装成 LaunchDaemon。
# 需要 sudo（会提示输入一次密码）；替换期间约 2–5 秒不可用。
set -euo pipefail

REPO="/Users/you/projects/mlx-batch-qwen3-rerank"
PLIST="$REPO/deploy/local.mlx-rerank.mac-studio.plist"
TARGET="/Library/LaunchDaemons/local.mlx-rerank.plist"
LABEL="local.mlx-rerank"

echo "[1/4] 停掉 nohup 起的临时进程"
pkill -f "bench/server_mlx.py" || true
sleep 1

echo "[2/4] 安装 plist"
sudo cp "$PLIST" "$TARGET"
sudo chown root:wheel "$TARGET"
sudo chmod 644 "$TARGET"

echo "[3/4] 注册到 launchd"
sudo launchctl bootout system "$TARGET" 2>/dev/null || true
sudo launchctl bootstrap system "$TARGET"

echo "[4/4] 等待健康检查"
code=""
for _ in $(seq 1 60); do
  code=$(curl -s -m 2 -o /dev/null -w "%{http_code}" http://127.0.0.1:18084/health || true)
  [ "$code" = "200" ] && break
  sleep 1
done

echo "health=$code"
if [ "$code" != "200" ]; then
  echo "启动失败，最近日志："
  tail -20 /Users/you/Library/Logs/mlx-rerank.err.log 2>/dev/null || true
  exit 1
fi

launchctl list | grep "$LABEL" || true
echo "完成。"
