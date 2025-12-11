# Chain Of Thought Prompting
from openai import OpenAI,RateLimitError, APIError
from dotenv import load_dotenv
import os
import json
import time
import requests
from pydantic import BaseModel,Field
from typing import Optional

'''
1. Zero-shot prompting: The model is given a direct question or task without prior examples. 
'''

load_dotenv()

gemini_api_key=os.getenv('GEMINI_API_KEY')

client=OpenAI(
    api_key=gemini_api_key,
    base_url='https://generativelanguage.googleapis.com/v1beta/openai/'
)

def get_current_weather(city:str):
    url=f'https://wttr.in/{city.lower()}?format=%C+%t'
    response=requests.get(url)

    if response.status_code==200:
        return f'The weather in {city} is {response.text}'
    return 'Something went wrong!'

avaiable_tools={
    "get_current_weather":get_current_weather
}

SYSTEM_PROMPT="""
                You're an expert AI Assistant in resolving user queries using chain of thought.
                You work on START, PLAN and OUTPUT steps.
                You need to first PLAN what needs to be done. The PLAN can be multiple steps.
                Once you think enough PLAN has been done, finally you can give an OUTPUT.
                You can also call a tool if required from the list of avaiable tools.
                For every tool call wait for the observe step which is the output from the called tool. 

                RULE:
                    - Strickly follow the follow the json output format
                    - Only run one step at a time.
                    - The sequance of step is START (where user give an input), PLAN (That can be multiple times) and finally OUTPUT (which is going to displayed to the user.)

                OUTPUT JSON Format:
                    {{
                        "step":"START" | "PLAN" | "OUTPUT " | 'Tool", "content":"string","tool":"string","input":"string"
                    }}     
                Avaiable Tools:
                - get_current_weather(city:str): Takes city name as an input string and returns the weather info about the city.

                    Example 1:
                    Q: Hey,, can you solve 2+3*5/10
                    START: Hey, Can you solve 2 + 3 * 5 / 10
                    PLAN: { "step": "PLAN": "content": "Seems like user is interested in math problem" }
                    PLAN: { "step": "PLAN": "content": "looking at the problem, we should solve this using BODMAS method" }
                    PLAN: { "step": "PLAN": "content": "Yes, The BODMAS is correct thing to be done here" }
                    PLAN: { "step": "PLAN": "content": "first we must multiply 3 * 5 which is 15" }
                    PLAN: { "step": "PLAN": "content": "Now the new equation is 2+ 15 / 10" }
                    PLAN: { "step": "PLAN": "content": "We must perform divide that is 15 / 10 = 1.5" }
                    PLAN: { "step": "PLAN": "content": "Now the new equation is 2 + 1.5" }
                    PLAN: { "step": "PLAN": "content": "Now finally lets perform the add 3.5" }
                    PLAN: { "step": "PLAN": "content": "Great, we have solved and finally left with 3.5 as ans" }
                    OUTPUT: { "step": "OUTPUT": "content": "Great, Finally output is: 3.5 }

                    Example 2:
                    Q: Hey, what is the weather of Delhi?
                    START: What is the weather of Delhi?
                    PLAN: { "step": "PLAN": "content": "Seems like user is interested getting the weather information of Delhi in India" }
                    PLAN: { "step": "PLAN": "content": "Lets see if we have any available tool from the list of available" }
                    PLAN: { "step": "PLAN": "content": "Great, we have get_weather tool available for this query." }
                    PLAN: { "step": "PLAN": "content": "I need to call get_weather tool for delhi as input for city" }
                    PLAN: { "step": "TOOL": "tool": "get_weather", "input": "delhi" }
                    PLAN: { "step": "OBSERVE": "tool": "get_weather", "input": "delhi" }
                    PLAN: { "step": "PLAN": "content": "Great, I got the weather info about delhi" }
                    OUTPUT: { "step": "OUTPUT": "content": "The cuurent weather in delhi is 20 C with some cloudy sky." }
            """

print("\n\n")

message_history=[{"role":"system","content":SYSTEM_PROMPT},]

user_query=input("Ask an question➡️:\t")
message_history.append({"role":"user","content":user_query})

# ? Structured output standard class
class Structured_output(BaseModel):
    step:str=Field(None,description='step taken by our agent to complete the task!')
    content:Optional[str]=Field(None,description="to instruct our agent!")
    tools:Optional[str]=Field(None,description='tools avaiable!')
    inputs:Optional[str]=Field(None,description="The input parms for our agent!")

while True:
    try:
        # Call the model
        response = client.chat.completions.parse(
            model="gemini-2.5-flash",
            response_format=Structured_output,
            messages=message_history
        )

        raw_result = response.choices[0].message.content

        # Append assistant message to history
        message_history.append({"role": "assistant", "content": raw_result})

        # # Parse JSON safely
        # try:
        #     parsed_result = json.loads(raw_result)
        # except json.JSONDecodeError:
        #     print("⚠️ Model returned invalid JSON, skipping…")
        #     continue
        parsed_result=response.choices[0].message.parsed
        step = parsed_result.step
        content = parsed_result.content

        if step == "START":
            print("🔥", content)
            continue

        if step == "PLAN":
            print("🧠", content)
            continue

        if step == "TOOL":
            tool_to_call=parsed_result.tools
            tool_input=parsed_result.inputs
            print(f"🛠️: {tool_to_call} ({tool_input})")
            
            tool_response=avaiable_tools[tool_to_call](tool_input)
            
            print(f"🛠️: {tool_to_call} ({tool_input}) = {tool_response}")

            message_history.append({
                "role":"developer","content":json.dumps(
                    {"step":"OBSERVE","tool":tool_to_call,"output":tool_input}
                )
            })
            continue

        if step == "OUTPUT":
            print("🤖", content)
            break

    except RateLimitError as e:
        print("⏳ Rate limit hit. Waiting 40 seconds...")
        time.sleep(40)
        continue

    except APIError as e:
        print("❌ API Error:", e)
        break


print("\n\n")


