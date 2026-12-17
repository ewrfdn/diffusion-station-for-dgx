# tasks.sqlite3 的增量迁移

先在 [tasks_db.py](../../models/tasks_db.py) 更新目标表结构，再在此目录添加 `0001_描述.py`、`0002_描述.py` 等脚本。已应用的脚本保留原文件名和内容。服务启动时在工作进程锁内按编号执行，成功记录写入 `schema_migration`。

例如，给已有的 `tasks` 表添加可空的 `note` 列时，在模型上声明 `note = TextField(null=True)`，再写一个独立的迁移文件。

```python
from peewee import TextField


def up(migrator, db):
    if db.table_exists("tasks"):
        migrator.migrate(migrator.add_column("tasks", "note", TextField(null=True)))
```

脚本在各仓库建表之前运行。单独使用过某个仓库的旧库可能缺少其他表，缺表时由对应仓库按最新模型建表。全新空库直接按最新模型创建，历史脚本只登记为已应用。新库也需要的初始数据应放在仓库初始化逻辑中。

迁移文件中写明当时的列定义，避免依赖以后可能改变的业务模型。默认情况下一个脚本和它的执行记录在同一事务中提交。涉及表重建时，在脚本里校验外键和迁移前后的数据，再用临时库验证中途失败和重复启动。
