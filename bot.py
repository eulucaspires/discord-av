import os
import asyncio
from collections import defaultdict
from dotenv import load_dotenv
import discord
import anthropic

load_dotenv()

DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
ANTHROPIC_API_KEY = os.environ["ANTHROPIC_API_KEY"]
CHANNEL_NAME = os.getenv("CHANNEL_NAME", "claude")
MODEL = "claude-opus-4-6"
MAX_TOKENS = 4096
# Máximo de mensagens mantidas no histórico por canal
MAX_HISTORY = 20

intents = discord.Intents.default()
intents.message_content = True
discord_client = discord.Client(intents=intents)
claude_client = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)

# Histórico de conversa por canal: {channel_id: [{"role": ..., "content": ...}]}
conversation_history: dict[int, list[dict]] = defaultdict(list)


def trim_history(channel_id: int) -> None:
    """Mantém no máximo MAX_HISTORY pares de mensagens no histórico."""
    history = conversation_history[channel_id]
    if len(history) > MAX_HISTORY:
        conversation_history[channel_id] = history[-MAX_HISTORY:]


@discord_client.event
async def on_ready() -> None:
    print(f"Bot conectado como {discord_client.user} (ID: {discord_client.user.id})")
    print(f"Escutando o canal: #{CHANNEL_NAME}")


@discord_client.event
async def on_message(message: discord.Message) -> None:
    # Ignora mensagens do próprio bot
    if message.author == discord_client.user:
        return

    # Só responde no canal correto
    if message.channel.name != CHANNEL_NAME:
        return

    # Ignora mensagens vazias
    user_text = message.content.strip()
    if not user_text:
        return

    channel_id = message.channel.id
    conversation_history[channel_id].append({"role": "user", "content": user_text})
    trim_history(channel_id)

    # Exibe indicador de digitação enquanto processa
    async with message.channel.typing():
        try:
            response_text = await get_claude_response(channel_id)
        except anthropic.APIStatusError as e:
            await message.channel.send(f"Erro na API do Claude ({e.status_code}): {e.message}")
            # Remove a mensagem do usuário do histórico se houve erro
            conversation_history[channel_id].pop()
            return
        except Exception as e:
            await message.channel.send(f"Erro inesperado: {e}")
            conversation_history[channel_id].pop()
            return

    conversation_history[channel_id].append({"role": "assistant", "content": response_text})

    # Discord tem limite de 2000 caracteres por mensagem
    if len(response_text) <= 2000:
        await message.channel.send(response_text)
    else:
        # Divide em chunks de 2000 caracteres sem cortar no meio de uma palavra
        chunks = split_message(response_text)
        for chunk in chunks:
            await message.channel.send(chunk)


async def get_claude_response(channel_id: int) -> str:
    """Envia o histórico para o Claude e retorna a resposta completa via streaming."""
    full_response: list[str] = []

    async with claude_client.messages.stream(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=(
            "Você é um assistente útil e amigável respondendo mensagens no Discord. "
            "Seja conciso quando possível. Use markdown quando apropriado."
        ),
        messages=conversation_history[channel_id],
    ) as stream:
        async for text in stream.text_stream:
            full_response.append(text)

    return "".join(full_response)


def split_message(text: str, limit: int = 2000) -> list[str]:
    """Divide uma mensagem longa em partes respeitando o limite do Discord."""
    chunks: list[str] = []
    while len(text) > limit:
        split_at = text.rfind(" ", 0, limit)
        if split_at == -1:
            split_at = limit
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip()
    if text:
        chunks.append(text)
    return chunks


if __name__ == "__main__":
    discord_client.run(DISCORD_TOKEN)
