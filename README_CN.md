[English](README.md)

# HapticGPT V2

**AI 触觉设计工作室 · AIR5212 公开预览版**

为游戏事件、交互反馈和音频提示设计振动效果。从文字提示、WAV 或程序化配方开始，比较候选波形，调整选中的信号，并预览映射后的设备指令。

![HapticGPT Studio 实际界面，展示程序化候选、波形和信号检查](assets/team-preview/offline-design.png)

## 可以体验什么

| 功能 | 预览版支持情况 |
| --- | --- |
| **文本生成触觉** | 安装本地 HapticGen Worker 后，使用上游模型生成多个候选。模型接受英文提示词，可选在线服务转换中文或混合输入。 |
| **音频生成触觉** | 安装 Sound2Hap CPU Worker 后，可从 WAV 生成振动。快速体验可导入内置合成音频。 |
| **触觉奖励模型** | 安装获准使用的权重后，用本组训练的评分器比较候选。快速体验提供 DSP 测量和设计约束检查。 |
| **AI 触觉设计智能体** | 可用离线规则规划器设计和调整振动，也可连接在线规划服务。支持查看方案、工具反馈及历史版本。 |
| **触觉信号可视化与编辑** | 查看波形和频谱，调整增益与包络，组合片段并导出支持的信号。 |
| **DualSense 输出** | 用 Simulation 预览数字设备指令。Windows 上可选通过 USB 手柄音频端点输出。 |
| **多语言界面** | 支持英语、简体中文和双语显示。 |

```mermaid
flowchart LR
  Text[文字] --> HapticGen[HapticGen]
  WAV[WAV 音频] --> Sound2Hap[Sound2Hap]
  HapticGen --> Candidates[候选和奖励模型评分]
  Sound2Hap --> Candidates
  Candidates --> Studio[工作室波形与 DSP 编辑器]
  Agent[智能体与程序化 DSP] --> Studio
  Studio --> Output[导出、仿真或 DualSense]
```

## 开始体验

1. 从 **Releases** 打开 **HapticGPT V2 Team Preview 2**，下载 `HapticGPT-Team-Preview-Windows.zip` 和 `SHA256SUMS.txt`。比对校验值后解压。安装 64 位 Python 3.13，并准备 Edge 等现代浏览器。
2. 双击 `Setup_HapticGPT.bat`，安装完成后双击 `Launch_HapticGPT.vbs` 打开工作室。
3. 在 **保存的演示 → Dragon Landing** 查看程序化样例，或按[快速体验指南](QUICKSTART.md)操作。结束后双击 `Stop_HapticGPT.vbs` 停止后台服务。

| 模式 | 所需条件 |
| --- | --- |
| **快速体验** | Windows x64、Python 3.13 和浏览器。首次安装需要联网，普通 CPU 即可。 |
| **完整工作室** | 独立模型环境和定版权重，可选在线规划凭据。Sound2Hap 支持 CPU，文本 CUDA 路径需兼容的 NVIDIA 环境。手柄可选。[完整安装](INSTALLATION.md) |
| **科研模式** | 独立科研环境，按授权获取冻结材料。[复现实验](RESEARCH_GUIDE.md) |

[Studio 首页](assets/team-preview/studio-home.png) · [文本输入](assets/team-preview/text-generation.png) · [合成 WAV 示例](assets/team-preview/audio-generation.png)

## 贡献与状态

HapticGen 和 Sound2Hap 提供上游生成模型。AIR5212 项目组负责工作室流程、DSP 与编辑、智能体集成、偏好评分及评价、信号来源记录和设备输出集成。[上游研究、引用和许可](THIRD_PARTY_NOTICES.md) · [团队协作](CONTRIBUTING.md)

快速体验使用程序化波形与合成音频。神经模型生成和学习式排序需要单独准备模型资源。工程评分可用于比较候选，人体感知需另行验证。Phase 16 覆盖单机 Windows 软件验证，第二台机器的完整安装和 DualSense 实机验收仍待完成。[版本说明](RELEASE_NOTES.md) · [常见问题](TROUBLESHOOTING.md)

本 AIR5212 课程项目的源码供公开查看，预览包可下载体验。项目组保留自有源码版权，尚未授予通用开源许可。GitHub 平台条款和单独标明的上游及素材许可分别适用。[许可和归属说明](THIRD_PARTY_NOTICES.md)
