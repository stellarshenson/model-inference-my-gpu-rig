#!/usr/bin/env bash
# DEF-ENV-9: killed vLLM leaves VLLM::EngineCore holding /dev/dxg under WSL2; nvidia-smi reports no pid.
set -u
[ "${1:-}" = --help ] && { echo "usage: gpu_holders.sh - list /dev/dxg holders; under WSL2 a killed vLLM leaves VLLM::EngineCore holding the GPU and nvidia-smi names no pid"; exit 0; }
holders() {
  for p in /proc/[0-9]*; do
    pid=${p#/proc/}
    readlink "$p"/fd/* 2>/dev/null | grep -qx /dev/dxg && echo "$pid $(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)"
  done
}
list=$(holders)
[ -n "$list" ] || { echo "no /dev/dxg holders"; exit 0; }
printf '%s\n' "$list"
