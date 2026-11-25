import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="feyn")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("mcp", help="Run the Feyn MCP server over stdio")
    args = parser.parse_args()
    if args.command == "mcp":
        from feyn.mcp import main as run_mcp

        run_mcp()


if __name__ == "__main__":
    main()
