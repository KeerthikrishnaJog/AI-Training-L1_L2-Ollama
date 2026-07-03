from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field


class Recipe(BaseModel):
    title: str = Field(description="Recipe title")
    ingredients: list[str] = Field(description="List of ingredients")
    instructions: list[str] = Field(description="Step-by-step instructions")
    cooking_time: str = Field(description="Estimated cooking time")
    nutrition: str = Field(description="Calories and macros per serving")

model = ChatOllama(model="gpt-oss:120b-cloud")
parser = PydanticOutputParser(pydantic_object=Recipe)

recipe_prompt_template = PromptTemplate(
    input_variables=["dish_name", "cuisine", "servings"],
    template=(
        "You are a recipe generator.\n"
        "Create a recipe using the following details:\n"
        "Dish Name: {dish_name}\n"
        "Cuisine: {cuisine}\n"
        "Servings: {servings}\n\n"
        "Include the following sections:\n"
        "1. Recipe title\n"
        "2. Ingredients list\n"
        "3. Step-by-step instructions\n"
        "4. Estimated cooking time\n\n"
        "5. Nutrition info per serving in one line with calories, protein, carbs, and fat\n\n"
        "{format_instructions}"
    ),
).partial(format_instructions=parser.get_format_instructions())

print("AI Recipe Generator")

dish_name = input("Dish Name: ").strip()
cuisine = input("Cuisine: ").strip()
servings = input("Servings: ").strip()

if not dish_name or not cuisine or not servings or not servings.isdigit():
    print("Please fill in all fields.")
    raise SystemExit

prompt = recipe_prompt_template.format(
    dish_name=dish_name,
    cuisine=cuisine,
    servings=servings,
)
parsed_recipe = None

for _ in range(3):
    response = model.invoke(prompt)
    try:
        candidate = parser.parse(response.content)
    except Exception:
        print("Invalid output. Retrying...")
        continue

    if (
        not candidate.title.strip()
        or not candidate.ingredients
        or not candidate.instructions
        or not candidate.cooking_time.strip()
        or not candidate.nutrition.strip()
    ):
        print("Missing field. Retrying...")
        continue

    parsed_recipe = candidate
    break

if parsed_recipe is None:
    print("Could not get a valid recipe.")
    raise SystemExit

print("\n________________________________________________")
print(parsed_recipe.model_dump_json(indent=2))