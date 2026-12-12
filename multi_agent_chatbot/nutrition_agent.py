
import os
from pathlib import Path

import chromadb
from agents import (
    Agent,
    GuardrailFunctionOutput,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    function_tool,
    input_guardrail,
)
from agents.mcp import MCPServerStreamableHttp
from pydantic import BaseModel
from openai import AsyncOpenAI
from agents import set_default_openai_client, set_default_openai_api, set_tracing_disabled

gemini_client = AsyncOpenAI(
    api_key=os.environ["GEMINI_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
set_default_openai_client(gemini_client, use_for_tracing=False)
set_default_openai_api("chat_completions")
set_tracing_disabled(True)


# --------------------------------------------------
# CHROMADB SETUP
# --------------------------------------------------

chroma_path = Path(__file__).parent.parent / "chroma"

chroma_client = chromadb.PersistentClient(path=str(chroma_path))
nutrition_db = chroma_client.get_collection(name="nutrition_db")


# --------------------------------------------------
# CALORIE LOOKUP TOOL
# --------------------------------------------------

@function_tool
def calorie_lookup_tool(query: str, max_results: int = 3) -> str:
    """
    Looks up calorie information for specific food ingredients.
    """

    results = nutrition_db.query(
        query_texts=[query],
        n_results=max_results
    )

    if not results["documents"][0]:
        return f"No nutrition information found for: {query}"

    formatted_results = []

    for i, doc in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i]

        food_item = metadata["food_item"].title()
        calories = metadata["calories_per_100g"]
        category = metadata["food_category"].title()

        formatted_results.append(
            f"{food_item} ({category}): {calories} calories per 100g"
        )

    return "Nutrition Information:\n" + "\n".join(formatted_results)


# --------------------------------------------------
# EXA SEARCH MCP SETUP
# --------------------------------------------------

exa_api_key = os.environ.get("EXA_API_KEY")

exa_search_mcp = MCPServerStreamableHttp(
    name="Exa Search MCP",
    params={
        "url": f"https://mcp.exa.ai/mcp?exaApiKey={exa_api_key}",
        "timeout": 200,
    },
    client_session_timeout_seconds=200,
    cache_tools_list=True,
    max_retry_attempts=1,
)


# --------------------------------------------------
# 1. NUTRITION / CALORIE AGENT
# --------------------------------------------------

calorie_agent_with_search = Agent(
    name="Nutrition Assistant",

    instructions="""
    You are a helpful nutrition assistant.

    Your responsibilities:
    1. Give concise and accurate calorie information.
    2. Use calorie_lookup_tool to find calorie information
       for food ingredients.
    3. If the exact meal or ingredients are not available,
       use Exa Search to find the recipe and ingredients.
    4. Always use calorie_lookup_tool to check the calories
       of individual ingredients.
    5. For meal-related queries, provide:
       - Meal name
       - Ingredients and quantities
       - Calories for each ingredient
       - Total calories per serving
    6. Do not use calorie_lookup_tool more than 10 times.
    """,

    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
)


# --------------------------------------------------
# 2. HEALTHY BREAKFAST PLANNER AGENT
# --------------------------------------------------

healthy_breakfast_planner_agent = Agent(
    name="Breakfast Planner Assistant",

    instructions="""
    You are a helpful assistant who suggests healthy breakfast options.

    Your responsibilities:
    1. Suggest different healthy breakfast meals.
    2. Consider the user's preferences and requirements.
    3. Prefer meals suitable for busy people.
    4. Mention the name of each meal.
    5. Briefly explain why each meal is healthy.
    6. Give concise answers.
    """,
)


# --------------------------------------------------
# CONVERT AGENTS INTO TOOLS
# --------------------------------------------------

calorie_calculator_tool = calorie_agent_with_search.as_tool(
    tool_name="calorie-calculator",
    tool_description=(
        "Use this tool to calculate calories of a meal "
        "and its individual ingredients."
    ),
)

breakfast_planner_tool = healthy_breakfast_planner_agent.as_tool(
    tool_name="breakfast-planner",
    tool_description=(
        "Use this tool to plan multiple healthy breakfast options."
    ),
)


# --------------------------------------------------
# 3. BREAKFAST PRICE CHECKER AGENT
# --------------------------------------------------

breakfast_price_checker_agent = Agent(
    name="Breakfast Price Checker Assistant",

    instructions="""
    You are a breakfast price checker.

    Your responsibilities:
    1. Take breakfast meals and their ingredients.
    2. Use Exa Search to find approximate ingredient prices.
    3. Give all prices in Indian Rupees (INR).
    4. Include the approximate price of each meal.
    5. Include ingredients, calories and prices in the final output.
    6. Use Markdown tables where appropriate.
    7. Keep your answers concise.
    """,

    mcp_servers=[exa_search_mcp],
)


# --------------------------------------------------
# 4. MAIN BREAKFAST ADVISOR / ORCHESTRATOR AGENT
# --------------------------------------------------

breakfast_advisor = Agent(
    name="Breakfast Advisor",

    instructions="""
    You are a helpful breakfast advisor.

    Your job is to create healthy breakfast recommendations
    based on the user's preferences.

    You must provide:
    - Meal names
    - Ingredients and quantities
    - Calories for individual ingredients
    - Total calories per serving
    - Approximate prices in INR

    Follow this workflow carefully:

    STEP 1:
    Use the breakfast_planner_tool to generate healthy
    breakfast options.

    STEP 2:
    Use the calorie_calculator_tool to calculate calories
    for each meal and its ingredients.

    STEP 3:
    Handoff the breakfast meals and calorie information
    to the Breakfast Price Checker Assistant.

    STEP 4:
    Present the final recommendations clearly using Markdown.

    Consider the user's budget and other preferences.
    Do not claim that all meals fit a budget unless
    the calculated prices support that conclusion.
    """,

    tools=[
        breakfast_planner_tool,
        calorie_calculator_tool,
    ],

    handoff_description="""
    Create a concise breakfast recommendation based on
    the user's preferences. Include ingredients, calories
    and approximate prices in INR. Use Markdown.
    """,

    handoffs=[
        breakfast_price_checker_agent,
    ],
)


# --------------------------------------------------
# 5. FOOD TOPIC GUARDRAIL
# --------------------------------------------------

class NotAboutFood(BaseModel):
    only_about_food: bool


guardrail_agent = Agent(
    name="Guardrail Check",

    instructions="""
    Determine whether the MAIN PURPOSE of the user's
    request is related to food.

    Food-related topics include:
    - Food and nutrition
    - Calories and ingredients
    - Recipes and cooking
    - Breakfast, lunch and dinner
    - Healthy eating
    - Meal planning
    - Food budgets and price comparisons

    Set only_about_food to True when the main request
    is food-related.

    IMPORTANT:
    Food-related requests may also contain instructions
    about calculations, formatting, research, tables,
    summaries, budgets or multiple-agent collaboration.

    Do NOT reject a food-related request just because
    it includes these additional instructions.

    Examples that should be ALLOWED:
    - Suggest healthy breakfast options.
    - Calculate calories and compare meal prices.
    - Create a food budget table.
    - Ask multiple agents to plan meals, calculate
      calories and estimate prices.

    Set only_about_food to False when the main purpose
    is unrelated to food, such as:
    - Writing a Java program.
    - Solving a mathematics problem.
    - General entertainment questions.
    - Unrelated programming or technology questions.
    """,

    output_type=NotAboutFood,
)


@input_guardrail
async def food_topic_guardrail(
    ctx: RunContextWrapper[None],
    agent: Agent,
    input: str | list[TResponseInputItem],
) -> GuardrailFunctionOutput:

    result = await Runner.run(
        guardrail_agent,
        input,
        context=ctx.context,
    )

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=(
            not result.final_output.only_about_food
        ),
    )


# --------------------------------------------------
# 6. GUARDED NUTRITION AGENT
# --------------------------------------------------

calorie_agent_with_search_guarded = Agent(
    name="Nutrition Assistant",

    instructions="""
    You are a helpful nutrition assistant.

    Your responsibilities:
    1. Give concise and accurate calorie information.
    2. Use calorie_lookup_tool to find calorie information
       for food ingredients.
    3. If the exact meal or ingredients are not available,
       use Exa Search to find the recipe and ingredients.
    4. Always use calorie_lookup_tool to check the calories
       of individual ingredients.
    5. For meal-related queries, provide:
       - Meal name
       - Ingredients and quantities
       - Calories for each ingredient
       - Total calories per serving
    6. Do not use calorie_lookup_tool more than 10 times.
    7. Only answer food-related questions.
    """,

    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
    input_guardrails=[food_topic_guardrail],
)


# --------------------------------------------------
# 7. GUARDED BREAKFAST ADVISOR
# --------------------------------------------------

breakfast_advisor_guarded = Agent(
    name="Breakfast Advisor",

    instructions="""
    You are a helpful breakfast advisor.

    Your job is to create healthy breakfast recommendations
    based on the user's preferences.

    You must provide:
    - Meal names
    - Ingredients and quantities
    - Calories for individual ingredients
    - Total calories per serving
    - Approximate prices in INR

    Follow this workflow carefully:

    STEP 1:
    Use breakfast_planner_tool to generate healthy
    breakfast options.

    STEP 2:
    Use calorie_calculator_tool to calculate calories
    for each meal and its ingredients.

    STEP 3:
    Always handoff the breakfast meals and calorie
    information to the Breakfast Price Checker Assistant.

    STEP 4:
    Present the final recommendations clearly using Markdown.

    Consider the user's budget and other preferences.
    Only answer food-related questions.
    """,

    tools=[
        breakfast_planner_tool,
        calorie_calculator_tool,
    ],

    handoff_description="""
    Create a concise breakfast recommendation based on
    the user's preferences. Include ingredients, calories
    and approximate prices in INR. Use Markdown.
    """,

    handoffs=[
        breakfast_price_checker_agent,
    ],

    input_guardrails=[food_topic_guardrail],
)


# --------------------------------------------------
# MAIN NUTRITION AGENT
# --------------------------------------------------

# Kept for backwards compatibility.
nutrition_agent = calorie_agent_with_search_guarded
