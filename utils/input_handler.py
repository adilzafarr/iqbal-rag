import typer

def get_user_input() -> str:
    return typer.prompt("Enter something (-1 to exit)")