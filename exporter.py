import sqlite3
import threading
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult


class SQLiteSpanExporter(SpanExporter):
    def __init__(self, db_path="traces.db"):
        self.lock = threading.Lock()
        # check_same_thread=False allows sharing the connection across threads safely when combined with synchronization locks
        self.conn = sqlite3.connect(db_path, check_same_thread=False)

        # Self-healing migration mechanism: drop older schema table if columns don't match
        cursor = self.conn.execute("PRAGMA table_info(spans)")
        columns = [row[1] for row in cursor.fetchall()]
        if columns and "trace_id" not in columns:
            self.conn.execute("DROP TABLE spans")
            self.conn.commit()

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS spans (
                trace_id TEXT,
                span_id TEXT,
                parent_span_id TEXT,
                name TEXT,
                start_time INTEGER,
                end_time INTEGER,
                input_tokens INTEGER,
                output_tokens INTEGER,
                cost REAL
            )
        """)
        self.conn.commit()

    def export(self, spans):
        with self.lock:
            for span in spans:
                attrs = dict(span.attributes or {})
                trace_id = format(span.context.trace_id, "032x")
                span_id = format(span.context.span_id, "016x")
                parent_span_id = (
                    format(span.parent.span_id, "016x") if span.parent else None
                )
                self.conn.execute(
                    "INSERT INTO spans VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        trace_id,
                        span_id,
                        parent_span_id,
                        span.name,
                        span.start_time,
                        span.end_time,
                        attrs.get("input_tokens"),
                        attrs.get("output_tokens"),
                        attrs.get("cost"),
                    ),
                )
            self.conn.commit()
        return SpanExportResult.SUCCESS

    def shutdown(self):
        with self.lock:
            self.conn.close()

    def force_flush(self):
        return True
