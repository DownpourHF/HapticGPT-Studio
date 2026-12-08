# GitHub 发布维护

HapticGPT-Studio 是 AIR5212 课程项目的公开预览。公开仓库保留独立的发布历史，`main` 由仓库所有者和获授权的协作者维护。普通访客可浏览源码、下载预览，以及按 GitHub 平台条款使用 Fork。团队源码尚未授予通用开源许可。 [许可与归属](THIRD_PARTY_NOTICES.md)

## 构建与审计

1. 在维护侧完成变更和验收，更新 `scripts/build_team_preview.py` 中的版本及 `RELEASE_NOTES.md`。已有 Git 标签和附件对应一份固定发布记录。
2. 使用固定的依赖锁重新构建，给新版本选用新的输出目录。运行下列命令，然后验证 ZIP、清单和内容扫描。

   ```powershell
   npm --prefix studio ci --no-audit --no-fund
   npm --prefix studio run build
   python scripts/build_team_preview.py --output review/team-preview-v2.0.0-team-preview.2
   python scripts/build_team_preview.py --verify review/team-preview-v2.0.0-team-preview.2/HapticGPT-Team-Preview-Windows.zip
   python scripts/audit_team_preview.py --zip review/team-preview-v2.0.0-team-preview.2/HapticGPT-Team-Preview-Windows.zip
   ```

3. 复核待发布的 Git 引用、文件及历史、第三方授权、姓名或提交署名、Release 附件、公开配置、截图和 Actions 记录。独立发布仓库只接收审核后的源码。编译产物随 Windows ZIP 分发。数据、权重、运行结果和凭据留在各自的受控位置。公开范围和分发权限有疑问时，请权利人确认后再上线。

## 推送与发布

1. 在独立发布仓库更新 `main`，从短期分支提交审核后的源码差异。按现有权限合并，并核对远程 `main` 的 commit 和 Git 树。普通访客使用 Issues 或 Fork 工作流，直接写入由 GitHub 仓库权限控制。
2. 在目标提交创建新 Pre-release 草稿。上传本版本的 `HapticGPT-Team-Preview-Windows.zip`、`SHA256SUMS.txt` 和 `PACKAGE_MANIFEST.tsv`。核对标签、差异、可见性和附件后发布。
3. 使用无 GitHub 登录凭据的访问方式验证两份 README、四张真实截图、源码和 Release。重新下载三项附件并比对 SHA-256。记录本次提交、附件和验证结果。

首次配置或变更可见性由负责人在确认团队、课程及材料分发权限后执行。发布目录与内部维护目录各自保留 Git 历史。 [GitHub 仓库可见性](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility) · [GitHub 仓库许可](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
