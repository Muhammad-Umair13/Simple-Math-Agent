import os
from agents import Agent,Runner, AsyncOpenAI, OpenAIChatCompletionsModel, function_tool
from agents.run import RunConfig
from dotenv import load_dotenv

load_dotenv()

Gemini_api_key = os.getenv("GEMINI_API_KEY")

if not Gemini_api_key:
    raise ValueError("Gemini_api_key is not found!")

client = AsyncOpenAI(
    api_key=Gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=client
)

config = RunConfig(
    model=model,
    model_provider=client,
    tracing_disabled=True    
)

@function_tool
def add(a:int,b:int)->int:
    print(f'Add tool Call')
    return a + b


Math_Tool_agent = Agent(
    name="Math Agent",
    instructions="""
    You are a helpful math agent.
    If the user asks to add numbers, call add tool
    If user give other calulation like substract or multiply etc do it without add tool.
""",
    model=model,
    tools=[add]
)

def main():
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("🤖 Welcome to the Math Agent")
    print("💡 Type 'exit' anytime to quit.")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(" ")
    
    while True:
        prompt = input("🟢 Your Question: ")
        if prompt.lower() in ["exit"]:
            print("👋 Exiting... Have a great day!")
            break
        result = Runner.run_sync(Math_Tool_agent,prompt,run_config=config)
        print("💬 Answer:", result.final_output)
main()