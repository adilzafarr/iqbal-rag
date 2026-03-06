import typer

def get_user_input() -> str:
    return typer.prompt("\n\n\nEnter something (-1 to exit)")