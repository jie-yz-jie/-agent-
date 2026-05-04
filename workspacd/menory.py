import sqlite3
import time
import logging

logger = logging.getLogger("lobster.memory")


class LobsterMemory:
    """基于 SQLite 的记忆层。

    包含两类数据：
    1. `conversations`：短期会话上下文（按 session_id 存消息）。
    2. `memories`：长期记忆（按 session_id 隔离，可分类、可设置过期时间）。
    """

    def __init__(self, db_path: str):
        # SQLite 数据库文件路径
        self.db_path = db_path
        # 初始化数据库表结构（若不存在则创建）
        self._init_db()

    def _conn(self):
        # 打开数据库连接；使用 Row 便于按列名读取字段
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        # WAL 模式在并发读写场景下更稳定
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self):
        # conversations: 存每轮对话消息
        # memories: 存长期记忆，按 (session_id, key) 唯一
        conn = self._conn()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                ts INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_conv_session ON conversations(session_id, ts);
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL DEFAULT 'default',
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                category TEXT DEFAULT 'general',
                importance INTEGER DEFAULT 5,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                expire_at INTEGER
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_mem_session_key ON memories(session_id, key);
        """
        )
        # 兼容旧数据库：旧版 memories 可能没有 session_id，也可能只有 key 的唯一索引
        mem_cols = conn.execute("PRAGMA table_info(memories)").fetchall()
        col_names = [r["name"] for r in mem_cols]
        if "session_id" not in col_names:
            conn.execute("ALTER TABLE memories ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'")
        conn.execute("DROP INDEX IF EXISTS idx_mem_key")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_mem_session_key ON memories(session_id, key)"
        )
        conn.commit()
        conn.close()
        logger.info("memory 数据库已就绪: %s", self.db_path)

    def add_message(self, session_id, role, content):
        """写入一条会话消息。"""
        conn = self._conn()
        conn.execute(
            "INSERT INTO conversations (session_id,role,content,ts) VALUES (?,?,?,?)",
            (session_id, role, content, int(time.time())),
        )
        conn.commit()
        conn.close()

    def get_context(self, session_id, max_turns=20):
        """读取最近 N 条上下文消息（按时间正序返回）。"""
        conn = self._conn()
        rows = conn.execute(
            "SELECT role, content FROM conversations WHERE session_id=? ORDER BY ts DESC LIMIT ?",
            (session_id, max_turns),
        ).fetchall()
        conn.close()
        # SQL 按 DESC 取最近消息，这里反转后变回对话自然顺序
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def store_memory(self, session_id, key, value, category="general", importance=5, expire_days=None):
        """存储或更新长期记忆。

        - 同一 session 下 key 已存在时使用 UPSERT 更新 value/category/importance/过期时间。
        - expire_days 为空时表示不过期。
        """
        now = int(time.time())
        expire_at = (now + expire_days * 86400) if expire_days else None
        conn = self._conn()
        conn.execute(
            "INSERT INTO memories (session_id,key,value,category,importance,created_at,updated_at,expire_at) "
            "VALUES (?,?,?,?,?,?,?,?) "
            "ON CONFLICT(session_id,key) DO UPDATE SET "
            "value=excluded.value, "
            "category=excluded.category, "
            "importance=excluded.importance, "
            "updated_at=excluded.updated_at, "
            "expire_at=excluded.expire_at",
            (session_id, key, value, category, importance, now, now, expire_at),
        )
        conn.commit()
        conn.close()

    def recall(self, session_id, key=None, category=None):
        """检索长期记忆。

        可选按 key 模糊匹配、按 category 精确过滤；自动排除已过期记录。
        仅返回当前 session_id 下的记忆。
        """
        now = int(time.time())
        sql = (
            "SELECT key, value, category FROM memories "
            "WHERE session_id=? AND (expire_at IS NULL OR expire_at > ?)"
        )
        params = [session_id, now]

        if key:
            sql += " AND key LIKE ?"
            params.append(f"%{key}%")
        if category:
            sql += " AND category = ?"
            params.append(category)

        sql += " ORDER BY importance DESC"
        conn = self._conn()
        rows = conn.execute(sql, params).fetchall()
        conn.close()
        return [{"key": r["key"], "value": r["value"], "category": r["category"]} for r in rows]

    def forget(self, session_id, key):
        """按 session_id + key 删除一条长期记忆。"""
        conn = self._conn()
        conn.execute("DELETE FROM memories WHERE session_id=? AND key=?", (session_id, key))
        conn.commit()
        conn.close()

    def all_memories_text(self, session_id):
        """将长期记忆拼接为可注入提示词的文本块。"""
        items = self.recall(session_id=session_id)
        if not items:
            return ""
        return "## 长期记忆\n" + "\n".join(
            f"- [{m['category']}] {m['key']}: {m['value']}" for m in items
        )

    def clear_session(self, session_id):
        """清空某个 session 的全部会话消息。"""
        conn = self._conn()
        conn.execute("DELETE FROM conversations WHERE session_id=?", (session_id,))
        conn.commit()
        conn.close()
