"""只读打开源库，在内存副本执行与工作台相同的图片迁移。"""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from server.app.migrations.generated_v1 import upgrade


def migrate(db):
    """只接受独立内存库。模拟一次性切换前的兼容扩表，不处理运行期的新写入。"""
    if db.in_transaction or db.execute("PRAGMA database_list").fetchone()[2]:
        raise ValueError("仅支持空闲的内存数据库连接")
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA recursive_triggers=ON")
    with db:
        db.execute("BEGIN IMMEDIATE")
        count = upgrade(db)
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("外键校验失败")
        return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="迁移前的 SQLite 源库或备份路径")
    args = parser.parse_args()
    uri = args.source.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(":memory:")) as db:
        with closing(sqlite3.connect(uri, uri=True)) as source:
            source.execute("PRAGMA query_only=ON")
            source.backup(db)
        first = migrate(db)
        replay = migrate(db)
        if replay or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("重复执行或完整性校验失败")
        print(f"新增 {first}，重跑新增 {replay}，外键和完整性校验通过")
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='lora_assets'").fetchone():
            protected, pruned = db.execute("""SELECT count(*), count(*) FILTER (WHERE is_pruned=1)
                                             FROM lora_checkpoints WHERE published_once=1""").fetchone()
            print(f"已保护检查点 {protected}，其中历史已清理 {pruned}")
        print("来源 / 生成状态 / 文件状态 / 条数 / 成功但缺哈希")
        for row in db.execute("""
            SELECT origin,status,file_state,count(*),sum(status='succeeded' AND file_sha256 IS NULL)
            FROM generated_images GROUP BY origin,status,file_state ORDER BY 1,2,3
        """):
            print(*row, sep=" / ")


if __name__ == "__main__":
    main()
