# 代码提交与贡献守则（Contributing Guidelines）

感谢参与 **DiffusionStation for DGX** 的开发与维护。为保障仓库安全、代码质量与可维护性，所有提交（Commit）和 Pull Request 必须遵守以下守则。

---

## 一、安全与隐私红线（严禁触碰）

在执行 `git add` 与 `git push` 之前，必须确保本次提交**绝对不包含**以下任何内容：

1. **密钥、密码与凭据**
   - `.env` 及任何 `.env.*` 本地环境文件（仅允许提交无真实值的 `.env.example`）
   - 任何 Fernet 加密密钥文件（`*.llm-key`、`.llm-key-*`）、私钥与证书（`*.key`、`*.pem`、`*.p12`、`id_rsa*`、`id_ed25519*`）
   - 真实的 LLM / VLM API Key、管理员密码 `APP_PASSWORD`、`APP_TOKEN`、`TRAIN_AGENT_TOKEN`、`cluster_secret` 或任何 Bearer Token
2. **本地运行数据与私有资产**
   - `data/` 目录及所有 SQLite 数据库文件（`*.sqlite3`、`*.db`、`*-wal`、`*-shm`）
   - 个人视频/图片素材、标注产物 `.json`、运行日志（`*.log`、`logs/`）
   - 大体积模型权重与数据集分片（`*.safetensors`、`*.ckpt`、`*.pt`、`*.pth`、`*.bin`、`*.tar`）
3. **本地私有化配置与个人主机痕迹**
   - 实机配置文件：`train-agent/agent.toml`、`train-agent/agent.*.toml`、`train-agent/deploy/rsyncd.*.conf`、`config.local.*`、`*.local.*`（仓库内仅保留脱敏后的 `*.example` 模板）
   - 严禁在代码、UI 默认值、配置模板或文档中硬编码个人 Linux/Windows 用户名、真实内网/公网 IP、私密主机名、个人绝对路径或内部网关地址；示例一律使用 `<user>`、`your-user`、`/path/to/...`、`replace-with-...` 等占位符。
4. **敏感信息误提交应急流程**
   - 若不慎将真实密钥或私有文件提交并推送到远端：
     1. **立即吊销并轮换**泄露的 API Key / Token / Password（切勿仅依赖改历史）。
     2. 使用 `git filter-repo` 或交互式重写清理提交历史并强制推送。
     3. 补全 `.gitignore` 规则防止再次引入。

---

## 二、Git 提交规范（Conventional Commits）

所有提交信息遵循 `<type>(<scope>): <subject>` 格式：

```text
feat(training): add LoRA alpha validation before ComfyUI publish
fix(webui): prevent stale polling after task deletion
docs(readme): update DGX Spark deployment guide
```

### 常用 `type`
- `feat`：新增功能或模块
- `fix`：修复缺陷
- `docs`：仅更新文档、注释或知识库
- `refactor`：重构代码（不改变外部行为）
- `perf`：性能优化
- `test`：新增或调整测试用例
- `chore`：构建脚本、依赖管理、`.gitignore`、工具配置等杂项
- `security`：安全加固、脱敏清理或凭据保护相关改动

### 常用 `scope`
- `server`、`webui`、`train-agent`、`docker`、`docs`、`knowledge`、`config`

### 提交粒度原则
- 每次提交聚焦**单一清晰的改动意图**，避免把无关格式化、依赖锁文件改动和功能代码混在一起。
- 严禁提交本地构建产物与虚拟环境（`.venv/`、`node_modules/`、`webui/dist/`、`__pycache__/`）。

---

## 三、分支管理与文档同步

1. **`main` 分支保持随时可用**：日常开发建议从 `main` 切出短生命周期分支（如 `feat/xxx`、`fix/xxx`、`docs/xxx`），验证通过后再合并。
2. **模板与代码同步更新**：
   - 新增或修改环境变量时，必须同步更新 `.env.example` 与 `README.md`。
   - 新增或修改 `train-agent` 配置项时，必须同步更新 `train-agent/agent.master.toml.example` 与 `train-agent/agent.worker.toml.example`。
3. **需求归档**：重要功能或架构变更请在 `docs/` 下补充 `YYYY-MM-DD_功能简述.md` 并在 `docs/README.md` 登记索引。

---

## 四、提交前自检清单（Pre-Commit Checklist）

每次提交推送前请逐项确认：

- [ ] **检查暂存区文件列表**：运行 `git status` 和 `git diff --cached --name-only`，确认没有 `.env`、`data/`、`*.llm-key`、`*.sqlite3`、实机 `agent.toml` 或临时文件。
- [ ] **复查改动内容**：运行 `git diff --cached`，确认无硬编码密码、API Key、个人用户名或私有路径。
- [ ] **运行测试与静态检查**（按涉及模块）：
  - 后端测试：`pytest server/tests`
  - 训练代理测试：`pytest train-agent/tests`
  - 前端检查与构建：`npm --prefix webui run lint` 与 `npm --prefix webui run build`
- [ ] **确认提交信息清晰**：符合 `<type>(<scope>): <subject>` 规范。
