
import os

import chainlit as cl
import dotenv

from agents import (
    InputGuardrailTripwireTriggered,
    Runner,
    SQLiteSession,
)

from nutrition_agent import (
    exa_search_mcp,
    breakfast_advisor_guarded,
)

from openai.types.responses import ResponseTextDeltaEvent

dotenv.load_dotenv()


# Start chatbot session
@cl.on_chat_start
async def on_chat_start():

    session = SQLiteSession("conversation_history")

    cl.user_session.set("agent_session", session)

    # Connect Exa Search MCP
    await exa_search_mcp.connect()


# Handle user messages
@cl.on_message
async def on_message(message: cl.Message):

    session = cl.user_session.get("agent_session")

    try:

        # Run the Multi-Agent Breakfast Advisor
        result = Runner.run_streamed(
            breakfast_advisor_guarded,
            message.content,
            session=session,
        )

        msg = cl.Message(content="")

        async for event in result.stream_events():

            # Stream final response token by token
            if (
                event.type == "raw_response_event"
                and isinstance(event.data, ResponseTextDeltaEvent)
            ):

                await msg.stream_token(token=event.data.delta)

                print(event.data.delta, end="", flush=True)

            # Display tool calls in Chainlit
            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):

                with cl.Step(
                    name=event.data.item.name,
                    type="tool"
                ) as step:

                    step.input = event.data.item.arguments

                    print(
                        f"\nTool call: {event.data.item.name} "
                        f"with args: {event.data.item.arguments}"
                    )

        await msg.update()

    except InputGuardrailTripwireTriggered:

        await cl.Message(
            content="Sorry! I can only answer food-related questions."
        ).send()


# Authentication
@cl.password_auth_callback
def auth_callback(username: str, password: str):

    if (username, password) == (
        os.getenv("CHAINLIT_USERNAME"),
        os.getenv("CHAINLIT_PASSWORD"),
    ):

        return cl.User(
            identifier="Student",
            metadata={
                "role": "student",
                "provider": "credentials",
            },
        )

    return None
