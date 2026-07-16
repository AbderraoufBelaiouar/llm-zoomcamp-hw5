import pandas as pd
from sqlalchemy import create_engine

# 1. Create a database connection engine
engine = create_engine("sqlite:///traces.db")

# 2. Read the entire database table into a DataFrame
df = pd.read_sql_table("spans", con=engine)

# 3. Explicitly convert nanosecond epoch timestamp to datetime
df["start_time"] = pd.to_datetime(df["start_time"], unit="ns")
df["end_time"] = pd.to_datetime(df["end_time"], unit="ns")

# 4. Calculate duration in seconds
df["duration_seconds"] = (df["end_time"] - df["start_time"]).dt.total_seconds()

print("=" * 60)
print("                    LLM RAG TELEMETRY SUMMARY")
print("=" * 60)

# Timing summary
timing = (
    df.groupby("name")["duration_seconds"]
    .agg(["count", "sum", "mean", "min", "max"])
    .reset_index()
)
timing.columns = ["Span Name", "Calls", "Total Sec", "Mean Sec", "Min Sec", "Max Sec"]
print("\n--- Execution Times (Seconds) ---")
print(timing.to_string(index=False))

# Token & Cost summary
token_spans = df[df["name"] == "llm"]
if not token_spans.empty:
    print("\n--- LLM Performance & Costs ---")
    total_in = token_spans["input_tokens"].sum()
    total_out = token_spans["output_tokens"].sum()
    total_cost = token_spans["cost"].sum()
    print(f"Total Input Tokens:  {int(total_in):,}")
    print(f"Total Output Tokens: {int(total_out):,}")
    print(f"Total Tokens:        {int(total_in + total_out):,}")
    print(f"Total Cost (USD):    ${total_cost:,.6f}")

# Trace Tree Hierarchy summary
print("\n--- Trace Call Hierarchy (per Trace ID) ---")
for tid, trace_group in df.groupby("trace_id"):
    print(f"\nTrace ID: {tid}")
    # Simple formatting of nesting using parent_span_id
    roots = trace_group[
        trace_group["parent_span_id"].isna() | (trace_group["parent_span_id"] == "")
    ]

    def print_node(node, indent=0):
        # find matching row details
        row = node.iloc[0]
        name = row["name"]
        dur = row["duration_seconds"]
        cost_str = (
            f" [Cost: ${row['cost']:,.6f}]"
            if pd.notna(row["cost"]) and row["cost"] > 0
            else ""
        )
        token_str = (
            f" [Tokens In/Out: {int(row['input_tokens'])}/{int(row['output_tokens'])}]"
            if pd.notna(row["input_tokens"])
            else ""
        )

        print(f"{'  ' * indent}- {name}: {dur:.4f}s{token_str}{cost_str}")

        # Recurse on children
        children_spans = trace_group[trace_group["parent_span_id"] == row["span_id"]]
        for _, child_group in children_spans.groupby("span_id"):
            print_node(child_group, indent + 1)

    for _, root_group in roots.groupby("span_id"):
        print_node(root_group)
print("=" * 60)
