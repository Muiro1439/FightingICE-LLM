# from pyftg.utils.gateway import get_async_gateway
from pyftg.socket.aio.gateway import Gateway
from pyftg.utils.logging import DEBUG, set_logging
import sys

sys.path.append("pythunder")
import asyncio

import typer
from typing_extensions import Annotated, Optional

from agent import SoundAgent
from dotenv import load_dotenv
from loguru import logger

load_dotenv()


app = typer.Typer(pretty_exceptions_enable=False)


async def start_process(
    host: str,
    port: int,
    character: str = "ZEN",
    game_num: int = 1,
    llm_model: str = "",
    shots: int = 0,
    prompt_generator: int = 1,
    persona: str = "",
    p2="MctsAi23i",
):
    for _ in range(game_num):
        # gateway = get_async_gateway(host, port, use_grpc)
        gateway = Gateway(host, port)
        agent1 = SoundAgent(
            llm_model=llm_model,
            shots=shots,
            prompt_generator=prompt_generator,
            persona=persona,
        )
        if persona == "" or persona is None:
            name = f"LLM_{llm_model}_{SoundAgent.get_agent_name(prompt_generator)}_{shots}_shots"
        else:
            name = f"LLM_{llm_model}_{SoundAgent.get_agent_name(prompt_generator)}_{persona}_{shots}_shots"
        name = name.replace("/", "_")
        logger.info(f"Agent name: {name}")
        # agent2 = DisplayInfo()
        gateway.register_ai(name, agent1)
        # gateway.register_ai("DisplayInfo", agent2)
        await gateway.run_game([character, character], [name, p2], 1)
        await gateway.close()


@app.command()
def main(
    host: Annotated[
        Optional[str], typer.Option(help="Host used by DareFightingICE")
    ] = "127.0.0.1",
    port: Annotated[
        Optional[int], typer.Option(help="Port used by DareFightingICE")
    ] = 31415,
    llm_model: Annotated[
        Optional[str], typer.Option("--llm_model", help="LLM model to use")
    ] = "ollama:mistral-nemo:12b",
    shots: Annotated[
        Optional[int],
        typer.Option("--few_shots", help="The number of shots for prompting"),
    ] = 0,
    prompt_generator: Annotated[
        Optional[int],
        typer.Option("--prompt_type", help="Prompt generator type"),
    ] = 1,
    game_num: Annotated[
        Optional[int],
        typer.Option("--game_num", help="The number of games to run"),
    ] = 1,
    persona: Annotated[
        Optional[str], typer.Option("--persona", help="Persona of agent")
    ] = "",
    p2: Annotated[
        Optional[str], typer.Option("--p2", help="The opponent")
    ] = "MctsAi23i",
):
    asyncio.run(
        start_process(
            host,
            port,
            llm_model=llm_model,
            shots=shots,
            prompt_generator=prompt_generator,
            game_num=game_num,
            persona=persona,
            p2=p2,
        )
    )


if __name__ == "__main__":
    set_logging(log_level=DEBUG)
    app()
