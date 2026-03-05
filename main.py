import typer
from llm.respond import generate_response
from utils.input_handler import get_user_input

app = typer.Typer()

@app.command()
def echo():
    while True:
        text = get_user_input()
        if text == "-1":
            typer.echo("Goodbye.")
            break

        typer.echo(generate_response(text))

if __name__ == "__main__":
    app()