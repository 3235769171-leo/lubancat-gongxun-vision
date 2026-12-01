#!/usr/bin/env bash
# 只看任务相关的输出（障碍物识别每秒一行的摘要也会显示）。Ctrl+C 退出
tail -n 40 -f /home/cat/Documents/Codex/2026-11-21/hi/work/ros_ws/sim.log | grep --line-buffered -E 'mission_planner|fake_scan|sim_base|obstacle_detector|ERROR|Traceback'
