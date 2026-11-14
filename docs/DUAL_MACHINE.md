# 两台电脑协作开发

项目与平台是两个独立私有仓库，每台电脑各克隆一份，并保持目录并列。Git 只同步已提交并推送的代码；不会自动上传正在编辑的文件，也不会更新服务器原有的非 Git 研究目录。

## 首次迁移

GitHub 初始项目版本来自已验证的 CPU 真机迁移包，原目录 `/share/personal/xiangzishang/code/active_reconstruction_agent` 仍保留且未修改。服务器开始使用 Git 工作流时，应在新的克隆目录编辑。原目录中晚于迁移基线的修改，需要在任务分支逐项比较、移入并提交；不要直接用旧目录覆盖整个克隆。

平台代码同样在独立目录准备。迁移前正在进行的研究工作可以继续完成，待合适的时间再切换工作目录。

## 日常修改

每个仓库单独操作。工作区干净时先更新主分支，再建立任务分支；分支按任务命名，两台机器使用不同分支名。

```bash
git status
git switch main
git pull --ff-only
git switch -c feat/right-wrist-camera

# 编辑并验证代码之后，显式选择本次需要提交的文件。
git add path/to/changed_file.py
git diff --cached
git commit -m "Support right wrist camera"
git push -u origin HEAD
```

通过 GitHub PR 合并到 `main`。另一台电脑完成当前工作后，再拉取主分支。未提交的修改应先提交到自己的任务分支；不要使用强制覆盖命令解决同步问题。

同一文件不同位置的改动通常可以合并；同一段冲突需要人工确认。任务分支落后于主分支时：

```bash
git fetch origin
git merge origin/main
# 若出现冲突，检查文件、编辑最终内容、验证后提交合并结果。
```

CPU/GPU、设备地址和机器路径使用本地配置。不要为两台机器长期维护互不合并的代码版本。依赖清单、源码和配置模板一起提交；虚拟环境、权重、日志、结果及凭据由 `.gitignore` 排除。

## 运行已验证版本

平台的 `scripts/build_robot_bundle.py` 从两个仓库产生独立的冻结部署目录；按生成的 README 安装和运行。需要发布时记录两个仓库的提交号，验证后分别打相同版本标签。机器人在停止任务后更新到新部署目录；避免在正在执行的代码目录直接拉取。

平台与项目通过 Telemetry v1 和文件适配器对接。项目内部重构后，只要协议保持兼容，平台可继续使用；改变输出或启动接口时同时更新适配器。
