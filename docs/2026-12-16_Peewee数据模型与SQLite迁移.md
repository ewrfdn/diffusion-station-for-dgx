# Peewee 数据模型与 SQLite 迁移

服务端共用 `APP_DB_PATH` 指定的 SQLite 文件，默认是 `data/tasks.sqlite3`。升级时运行 `python -m pip install -r server/requirements.txt` 并重启后端。原有文件路径、密钥文件、表名和外键关系保持不变。

## 代码位置

每张业务表在 `server/app/models/` 和 `server/app/services/` 下各有一个同名文件。以 `tasks` 表为例，[models/tasks.py](../server/app/models/tasks.py) 定义字段、约束和索引，[services/tasks.py](../server/app/services/tasks.py) 负责创建、领取和更新任务，[services/task_workflow.py](../server/app/services/task_workflow.py) 组织抽帧和标注流程。

| 位置 | 职责 |
| --- | --- |
| [models/](../server/app/models/) | 34 张业务表各有一个 Peewee 模型。文件名为 `<Meta.table_name>.py`。 |
| [`models/__init__.py`](../server/app/models/__init__.py) | 导出模型，按六组初始化。新增表时在这里导入模型，按外键依赖顺序加入对应的 `*_MODELS` 元组。 |
| [models/base_model.py](../server/app/models/base_model.py) | `BaseModel.connection` 按路径打开连接并启用外键。`DatabaseService` 提供 `_database()` 和 `_connect()`，后者通过 `sqlite_connection` 保留原生 SQL 的事务行为。 |
| [services/](../server/app/services/) | 每张表的读写逻辑放在同名文件中，例如 [train_jobs.py](../server/app/services/train_jobs.py) 管理训练任务，[train_metrics.py](../server/app/services/train_metrics.py) 记录训练指标。 |
| [services/training.py](../server/app/services/training.py) | `TrainingService` 组合训练相关服务，共享数据库路径和资源锁。[TrainingTableService](../server/app/services/base_service.py) 为各表服务保留对它的引用。 |
| [llm/](../server/app/llm/) | 封装模型调用、协议适配、图片预处理、参考图、自动标注和候选图评审。 |
| [utils/](../server/app/utils/) | 复用[错误类型](../server/app/utils/errors.py)、[哈希计算](../server/app/utils/hashing.py)、[路径检查](../server/app/utils/paths.py)、[时间格式](../server/app/utils/time.py)、[ID 生成](../server/app/utils/ids.py)和 [JSON 字段解析](../server/app/utils/json_fields.py)。 |
| [schemas/](../server/app/schemas/) | 定义请求、响应和其他非数据库数据结构及校验规则，例如 [任务参数](../server/app/schemas/tasks.py)。 |
| [migrations/runner.py](../server/app/migrations/runner.py) | `run_migrations` 运行编号迁移。`initialize_schema` 按模型组建表，兼容旧库，完成补列和数据转换后再创建索引。 |
| [migrations/evaluation_schema.py](../server/app/migrations/evaluation_schema.py) | SQLite 触发器校验缓存清单与编码的对应关系，保护评测输入、生成参数和提示词快照。 |
| [migrations/tasks_db/](../server/app/migrations/tasks_db/README.md) | 按编号保存历史升级脚本。新增或修改字段时参考目录中的迁移示例。 |

## 图片标注与模型调用

内置提示词统一放在 [llm/prompts/](../server/app/llm/prompts/)。[标注对话](../server/app/llm/prompts/captioning.py)定义参考图说明、确认语和目标图指令。[评审模板](../server/app/llm/prompts/preference_review.py)包含两两比较和打分规则，模板摘要仅覆盖固定指令。[连接测试](../server/app/llm/prompts/connection.py)使用单独的测试提示词。用户自定义模板的正文和角色来自创建任务时保存的快照。

[标注执行器](../server/app/llm/captioning.py)组织[目录扫描](../server/app/llm/scanning.py)、[参考图快照](../server/app/llm/references.py)和[输入图片处理](../server/app/llm/images.py)。[模型客户端](../server/app/llm/client.py)管理请求、重试和暂停。[协议适配入口](../server/app/llm/adapters.py)按配置选择 [OpenAI](../server/app/llm/openai.py)、[Anthropic](../server/app/llm/anthropic.py) 或 [Gemini](../server/app/llm/gemini.py)，由对应模块构造请求、解析文本并统计用量。[候选图评审](../server/app/llm/preference_review.py)复用同一客户端。

[供应商](../server/app/services/llm_providers.py)、[模型配置](../server/app/services/llm_models.py)、[调用记录](../server/app/services/llm_calls.py)和[标注条目](../server/app/services/caption_items.py)的数据库操作按表名查找。调用外部模型时不持有数据库写事务。跨接口错误通过 [ServiceError](../server/app/utils/errors.py) 传递状态码和消息，由 [HTTP 入口](../server/app/main.py) 和 [MCP 入口](../server/app/mcp_tools/server.py) 分别处理。

## 连接与事务

查询显式传入当前的 `db`，同一进程可同时访问不同路径。新旧代码需要共享写事务时，在 `db.atomic("IMMEDIATE")` 内将 `db.connection()` 交给执行原生 SQL 的函数。示例见 [任务创建](../server/app/services/tasks.py) 和 [模板编辑](../server/app/services/prompt_templates.py)。

数据库默认值用 `constraints=[Default(...)]` 声明，保证 SQL 和 ORM 写入一致。旧库的抽帧哈希与标签缺失时保留 `NULL` 供后续补算。[抽帧回填](../server/app/migrations/extraction_migration.py)完成后执行[旧标注合并](../server/app/migrations/caption_schema.py)，保留条目编号、调用记录和任务摘要。预缓存任务重建时从回调事件恢复进度。

## 训练与评测兼容

[训练采样和评测来源查询](../server/app/services/generated_sources_v1.py)同时供旧库回填和在线写入使用。保留 v1 查询对应的历史列定义。若表结构不再兼容，为新写入另建查询版本，确保旧库仍可执行原迁移。

单条编码和清单继续使用 `val_prompt_embeddings` 和 `val_prompt_cache_items`。训练采样与独立评测明细分别保存在 `lora_samples` 和 `lora_eval_samples`，通过可空的 `generated_image_id` 关联 `generated_images`。缺少 `file_sha256` 或 `file_size_bytes` 时只补列，历史图片的哈希仍在首次访问时计算。

评测图片保留提示词、种子和编码键。评测结束后删除原 LoRA 或缓存时，批次中的关联字段可置空，历史快照、图片与评价继续保留。迁移不会生成编码、读取训练权重或启动训练。

批量生图与普通评测共用 [lora_eval_runs](../server/app/models/lora_eval_runs.py)。批量任务用 [preference_groups](../server/app/models/preference_groups.py) 保存提示词和种子快照，用 [preference_candidates](../server/app/models/preference_candidates.py) 关联候选图片，用 [preference_annotations](../server/app/models/preference_annotations.py) 记录投票和决策。

## 验证

用 `python -m pytest server/tests` 运行后端测试。[数据库结构测试](../server/tests/test_database_schema.py)核对实际建表结果、模型文件名和导出的模型类，确保表名与模型、服务文件名一致。后端测试还使用独立临时库验证新库建表、旧库升级、重复启动、编号迁移失败回滚、数据库路径隔离、标注历史与训练缓存恢复。
