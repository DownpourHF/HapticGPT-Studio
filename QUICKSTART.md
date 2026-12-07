# Quick Demo on Windows / Windows 快速体验

1. Install [64-bit Python 3.13](https://www.python.org/downloads/release/python-3137/) and select **Add python.exe to PATH**. Extract `HapticGPT-Team-Preview-Windows.zip` into a folder you can write to.
2. Double-click `Setup_HapticGPT.bat`. The first run needs internet access for Python packages. After **Quick Demo is ready**, double-click `Launch_HapticGPT.vbs`.
3. Open **Saved Demos → Dragon Landing** to inspect a project-owned procedural sample. Try **Library** for more waveforms, or **New design** and send `DSP 80 Hz for 1 second` to the offline Agent. Use **Editor** for DSP and **Experience Lab → Simulation** to view rendered device commands.
4. Use the top language menu for English, 简体中文, or both. Double-click `Stop_HapticGPT.vbs` to close the background Studio.

1. 安装 64 位 Python 3.13，勾选 **Add python.exe to PATH**，然后将 Windows ZIP 完整解压到可写目录。
2. 双击 `Setup_HapticGPT.bat`。首次安装需要联网下载 Python 依赖。看到 **Quick Demo is ready** 后双击 `Launch_HapticGPT.vbs`。
3. 进入 **保存的演示 → Dragon Landing** 查看自有合成波形。也可在素材库打开波形，在 **新建设计** 中用离线 Agent 输入 `DSP 80 Hz for 1 second`，在编辑器调整信号，或在体验室连接仿真设备。
4. 顶部菜单可以切换语言。结束后双击 `Stop_HapticGPT.vbs`。

The offline Agent and DSP run locally. Saved Demos are scripted procedural designs and **Use demo audio** attaches synthetic input. The AI model tabs require separate model setup for neural generation and Reward scores. The Simulation device displays digital commands without a controller. [Full Studio setup](INSTALLATION.md) · [Troubleshooting](TROUBLESHOOTING.md)

![Studio waveform and offline Agent in Windows Quick Demo](assets/team-preview/offline-design.png)
