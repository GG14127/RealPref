import openai
from openai import OpenAI
import json
import random
random.seed(42)
import numpy as np
import torch
import os
import re
from datetime import datetime, timedelta
from sentence_transformers import util
import ast
import hashlib
import base64
from tqdm import tqdm
from prompts import *
from utils import *
from typing import Mapping, Dict, Any, Optional
import logging
import time
from dotenv import load_dotenv
load_dotenv()


# LLM client
openai_api_key = os.getenv("OPENAI_API_KEY")
openai_client = OpenAI(api_key=openai_api_key)
openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
openrouter_client = OpenAI(api_key=openrouter_api_key, base_url="https://openrouter.ai/api/v1")
IS_OPENAI = False
IS_OPENROUTER = True

# specify file dir
template_dir = "./template/"
output_dir = "./test_data/"

# template files
profile_template_file = os.path.join(template_dir, "profile_template.json")
event_template_file = os.path.join(template_dir, "event_template.json")
preference_template_file = os.path.join(template_dir, "preference_template.json")
conversation_template_file = os.path.join(template_dir, "conversation_template.json")
qa_template_file = os.path.join(template_dir, "qa_template.json")

# output files
output_profiles_file = os.path.join(output_dir, "profiles.json")
random_conversation_file = os.path.join(output_dir, "random_conversation.json")

def datafile_uid(uid):
    return os.path.join(output_dir, f"data_{uid}_profile.json")

def event_conversation_file_uid(uid):
    return os.path.join(output_dir, f"data_{uid}_event_conversation.json")

def pref_conversation_file_uid(uid):
    return os.path.join(output_dir, f"data_{uid}_pref_conversation.json")

def qa_file_uid(uid):
    return os.path.join(output_dir, f"data_{uid}_qa.json")


def gen_random_conversation(is_router, client, model, conversation_template_file, random_conversation_file, n, restart=False):
    conversation_template = read_json(conversation_template_file)
    random_conversation = {}
    if not restart: 
        if os.path.exists(random_conversation_file):
            random_conversation = read_json(random_conversation_file)
    prompts = prompts_for_random_conversation(conversation_template, n)
    generated_content = query_llm_json_with_retries(is_router, client, model=model, sys_prompt=None, prompt=prompts)
    start_id = len(random_conversation) + 1
    # Align session ids
    for i, v in enumerate(generated_content.values()):
        random_conversation[f"session_{start_id + i}"] = v
    save_json(random_conversation, random_conversation_file)
    return