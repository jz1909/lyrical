import typer

app = typer.Typer(no_args_is_help=True)


@app.command()
def ingest():
    print("Not implemented yet")


@app.command()
def enrich():
    print("Not implemented yet")


@app.command()
def align():
    print("Not implemented yet")


@app.command()
def preview():
    print("Not implemented yet")


@app.command()
def render():
    print("Not implemented yet")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
