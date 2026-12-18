# tasks.sqlite3 的增量迁移

先在 [models/](../../models/) 更新目标表结构。每张业务表对应一个模型文件，文件名为 `<Meta.table_name>.py`。新增表时在 [`models/__init__.py`](../../models/__init__.py) 导入模型，按外键依赖顺序加入对应的 `*_MODELS` 元组。在 [services/](../../services/) 下用同名文件实现该表的读写操作。

旧库需要升级时，在本目录按顺序新增 `NNNN_描述.py` 迁移脚本。已应用的脚本保留原文件名和内容。服务启动时在工作进程锁内按编号执行，成功记录写入 `schema_migration`。

例如，给已有的 `tasks` 表添加可空的 `note` 列时，在 [models/tasks.py](../../models/tasks.py) 的 `Task` 模型上声明 `note = TextField(null=True)`，再写一个独立的迁移文件。

```python
from peewee import TextField


def up(migrator, db):
    if db.table_exists("tasks"):
        migrator.migrate(migrator.add_column("tasks", "note", TextField(null=True)))
```

脚本在各服务建表之前运行。旧库可能只初始化过部分模型组，缺表时由对应服务按最新模型建表。全新空库直接按最新模型创建，历史脚本只登记为已应用。新库也需要的初始数据应放在服务初始化逻辑中。

迁移文件中写明当时的列定义，避免依赖以后可能改变的业务模型。默认情况下一个脚本和它的执行记录在同一事务中提交。涉及表重建时，在脚本里校验外键和迁移前后的数据，再用临时库验证中途失败和重复启动。
