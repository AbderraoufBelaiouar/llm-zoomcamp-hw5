import sys


def main():
    print("=" * 50)
    print("   LLM Zoomcamp Homework 5: Telemetry Service CLI")
    print("=" * 50)
    print("1. Run RAG Pipeline (with OpenTelemetry Tracing)")
    print("2. Run Telemetry Analyser (View Statistics)")
    print("3. Exit")
    print("-" * 50)

    choice = input("Select an option (1-3): ").strip()

    if choice == "1":
        print("\nStarting RAG pipeline tracing demo...")
        import ConsoleSpanExporter  # noqa: F401
    elif choice == "2":
        print("\nReading telemetry database...")
        import analyser  # noqa: F401
    elif choice == "3":
        print("\nExiting. Have a nice day!")
        sys.exit(0)
    else:
        print("\nInvalid choice. Please select 1, 2, or 3.")


if __name__ == "__main__":
    main()
