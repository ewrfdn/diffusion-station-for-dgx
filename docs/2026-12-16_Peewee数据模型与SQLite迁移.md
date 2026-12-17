# Peewee 数据模型与 SQLite 迁移

服务端的六个仓库共用 `APP_DB_PATH` 指定的 SQLite 文件，默认是 `data/tasks.sqlite3`。升级时运行 `python -m pip install -r server/requirements.txt` 并重启后端。原有文件路径、密钥文件、表名和外键关系保持不变。

## 代码位置

| 位置 | 职责 |
| --- | --- |
| [base.py](../server/app/models/base.py) | `BaseModel.connection` 按路径打开和关闭连接，启用外键。仓库通过 `_database()` 执行 Peewee 查询，已有 SQL 通过 `_connect()` 保留原事务行为。 |
| [tasks_db.py](../server/app/models/tasks_db.py) | 定义这个数据库的全部表、约束和索引。新表要加入对应仓库的模型组。将来新增独立数据库时另建模型文件。 |
| [migrations.py](../server/app/models/migrations.py) | 运行编号迁移，兼容引入 Peewee 前的旧库。各仓库能独立初始化，旧表补列和数据转换完成后再创建索引。 |
| [evaluation_schema.py](../server/app/models/evaluation_schema.py) | 保留 SQLite 触发器，校验缓存清单与编码的对应关系，保护评测输入、生成参数和提示词快照。 |
| [增量迁移目录](../server/app/migrations/tasks_db/README.md) | 新增和修改字段时的脚本约定与示例。 |

## 连接与事务

查询显式传入当前的 `db`，同一进程可同时访问不同路径。新旧代码需要共享写事务时，在 `db.atomic("IMMEDIATE")` 内将 `db.connection()` 交给执行原生 SQL 的函数。示例见 [任务创建](../server/app/models/tasks.py) 和 [模板编辑](../server/app/models/prompts.py)。

数据库默认值用 `constraints=[Default(...)]` 声明，保证 SQL 和 ORM 写入一致。旧库的抽帧哈希与标签缺失时保留 `NULL` 供后续补算。旧标注合并在抽帧回填之后执行，保留条目编号、调用记录和任务摘要。预缓存任务重建时从回调事件恢复进度。

## 训练与评测兼容

模型覆盖现有 27 张业务表。单条编码和清单继续使用 `val_prompt_embeddings` 和 `val_prompt_cache_items`。训练采样与独立评测图片分别保存在 `lora_samples` 和 `lora_eval_samples`。缺少 `file_sha256` 或 `file_size_bytes` 时只补列，历史图片的哈希仍在首次访问时计算。

评测图片保留提示词、种子和编码键。评测结束后删除原 LoRA 或缓存时，批次中的关联字段可置空，历史快照、图片与评价继续保留。迁移不会生成编码、读取训练权重或启动训练。

## 验证

用 `python -m pytest server/tests` 运行后端测试。重点覆盖新库建表、旧库升级、重复启动、编号迁移失败回滚、数据库路径隔离、标注历史与训练缓存恢复。测试使用独立临时库。
