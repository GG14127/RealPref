import openai
from openai import OpenAI
import json
import random
random.seed(42)
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from tqdm import tqdm
from prompts import *
from utils import *
from typing import Mapping, Dict, Any, Optional
import time
import asyncio
from dotenv import load_dotenv
load_dotenv()

def read_json(filename):
    with open(filename, 'r') as file:
        data = json.load(file)
    return data


def save_json(data, filename):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with open(filename, 'w') as file:
        json.dump(data, file, indent=4)


def read_personas(filename="./data/persona_hub.jsonl"):
    with open(filename, 'r') as file:
        all_personas = file.readlines()
    return all_personas


def select_personas(n, filename="./data/persona_hub.jsonl"):
    all_personas = read_personas(filename)
    selected_persona = [json.loads(persona)["persona"] for persona in random.sample(all_personas, k=n)]
    return {"persona": selected_persona}


def extract_json(text: str):
    """
    Input string type text with json data included.
    Output the extracted json format data.
    """
    code_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if code_block:
        json_str = code_block.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            json_str = brace_match.group(0)
        else:
            raise ValueError("No JSON Data Found.")
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON Decode Error: {e}\n Json String:\n{json_str}")
    

def query_llm_json_with_retries(is_router, client, model, sys_prompt, prompt, max_retries=3, retry_interval_sec=5):
    """
    input a single prompt, query llm client, output extracted json format data.
    """
    for n_attempts_remaining in range(max_retries, 0, -1):
        if sys_prompt:
            input = [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": prompt},
                    ]
        else:
            input = [
                        {"role": "user", "content": prompt},
                    ]
        try:
            if not is_router:
                response = client.responses.create(
                    model=model,
                    input=input
                )
                json_str = response.output_text
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=input)
                json_str = response.choices[0].message.content
            json_content = extract_json(json_str)
            return json_content
        except Exception as e:
            print(f"Error: {e}")
            print(f"Error exception. Retring in {retry_interval_sec} sec... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
            time.sleep(retry_interval_sec)
    return {}


def query_llm_with_retries(is_router, client, model, sys_prompt, prompt, max_retries=2, retry_interval_sec=5, **kwargs):
    """
    input a single prompt, query llm client, output raw generated content.
    """
    for n_attempts_remaining in range(max_retries, 0, -1):
        if sys_prompt:
            input = [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": prompt},
                    ]
        else:
            input = [
                        {"role": "user", "content": prompt},
                    ]
        try:
            if not is_router:
                response = client.responses.create(
                    model=model,
                    input=input
                )
                generated_content = response.output_text
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=input
                    )
                generated_content = response.choices[0].message.content
            return generated_content
        except:
            print(f"Error exception. Retring in {retry_interval_sec} sec... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
            time.sleep(retry_interval_sec)
    return {}


def query_llm_with_retries_input(is_router, client, model, input, max_retries=2, retry_interval_sec=5):
    """
    formatted history message list as input, query llm client, output raw generated content.
    """
    for n_attempts_remaining in range(max_retries, 0, -1):
        try:
            if not is_router:
                response = client.responses.create(
                    model=model,
                    input=input
                )
                generated_content = response.output_text
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=input
                    )
                generated_content = response.choices[0].message.content
            return generated_content
        except:
            print(f"Error exception. Retring in {retry_interval_sec} sec... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
            time.sleep(retry_interval_sec)
    return {}