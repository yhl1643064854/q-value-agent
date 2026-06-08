#!/usr/bin/env bash
# AutoDL / 国内网络环境变量配置
# 用法: source setup_env.sh

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

echo "HF_ENDPOINT=$HF_ENDPOINT"
echo "HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
