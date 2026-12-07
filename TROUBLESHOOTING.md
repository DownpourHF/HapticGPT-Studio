# Troubleshooting / 常见问题

| Symptom | Action |
| --- | --- |
| Setup reports missing Python | Install 64-bit Python 3.13 with PATH enabled. Reopen your terminal or double-click Setup again. For an existing installation outside PATH, run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup_hapticgpt.ps1 -Python "<path to python.exe>"`. |
| Package installation fails | Open the newest log under `runs/setup/`. Check access to PyPI and the failing package, then rerun Setup. Completed packages are reused. The source checkout also needs npm when `studio/dist` is absent. |
| VBS fails to start or a browser does not open | Check `runs/studio/launcher.log`, then open `http://127.0.0.1:8765/` after a successful start. If Windows Script Host is disabled, run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\launch_hapticgpt.ps1` from the project directory. The process-scoped flag leaves machine policy intact. |
| Default port belongs to another program | Use the PowerShell launcher with `-Port 8766`. The normal Stop entry uses the workspace owner record to find the service. |
| Generation or scoring is unavailable | Open Studio Settings and check the worker readiness. See [Full Studio](INSTALLATION.md). Saved Demos, the DSP editor and local Rule Agent remain usable. |
| Online Agent is unavailable | Choose the Rule Planner, or check your own provider settings and retry from Settings. For HapticGen, you can type a printable English model prompt manually. |
| Device is unavailable | Choose Simulation. For USB DualSense, connect only when ready and verify the selected device in Experience Lab. |
| Stop is slow | Let the active task reach its shutdown boundary and retry Stop. Check `launcher.log` and `last-shutdown.json`. |

运行截图或日志可用于组内反馈。发送前移除凭据、自定义服务地址、个人输入和本机路径。安装和启动请分别查看 `runs/setup/` 和 `runs/studio/launcher.log`。
