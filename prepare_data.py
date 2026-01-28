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
from tqdm import tqdm
from prompts import *
from utils import *
from typing import Mapping, Dict, Any, Optional
import logging
import time
import argparse
from dotenv import load_dotenv

# ------------------- function for dependent file paths ------------------- #

def datafile_uid(uid):
    return os.path.join(output_dir, f"user/{uid}/data_{uid}_profile.json")

def event_conversation_file_uid(uid):
    return os.path.join(output_dir, f"user/{uid}/data_{uid}_event_conversation.json")

def pref_conversation_file_uid(uid):
    return os.path.join(output_dir, f"user/{uid}/data_{uid}_pref_conversation.json")

def qa_file_uid(uid, prefkey="Pref_init"):
    if prefkey == "Pref_init":
        return os.path.join(output_dir, f"user/{uid}/data_{uid}_qa.json")
    elif prefkey == "Pref_generalized":
        return os.path.join(output_dir, f"user/{uid}/data_{uid}_qa_infer.json")

# ------------------- function for generation pipeline ------------------- #

def generate_profiles(is_router, client, model, profile_template_file, selected_personas, start_id, id_num, output_profiles_file):
    """
    Given selected persona, generate detailed user profile (demographics and expanded persona).
    """
    profile_template = read_json(profile_template_file)
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    personas = selected_personas["persona"][start_id - 1: start_id + id_num - 1]
    prompt = prompts_for_expanding_personas(personas, profile_template)
    generated_content = query_llm_json_with_retries(is_router, client, model=model, sys_prompt=None, prompt=prompt)
    profiles = {}
    if os.path.exists(output_profiles_file):
        profiles = read_json(output_profiles_file)
    for i, v in enumerate(generated_content.values()):
        profiles[uids[i]] = v
    save_json(profiles, output_profiles_file)
    return


def generate_general_event(is_router, client, model, event_template_file, output_profiles_file, start_id, id_num):
    """
    Given user profiles, generate life event history.
    """
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    profiles = read_json(output_profiles_file)
    event_templates = read_json(event_template_file)
    for uid in tqdm(uids):
        profile = profiles[uid]
        prompt = prompts_for_general_event_generation(profile, event_templates)
        generated_content = query_llm_json_with_retries(is_router, client, model=model, sys_prompt=None, prompt=prompt)
        generated_content["Events"] = sorted(generated_content["Events"], key = lambda x:x["Date"])
        profile["Events"] = generated_content["Events"]
        save_json(profile, datafile_uid(uid))
    return


def generate_preference(is_router, client, model, preference_template_file, start_id, id_num):
    """
    Given user profiles and life event history, generate a list of original preferences.
    """
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    preference_template = read_json(preference_template_file)
    for uid in tqdm(uids):
        profile = read_json(datafile_uid(uid))
        prompt = prompts_for_preference_generation(profile, preference_template)
        generated_content = query_llm_json_with_retries(is_router, client, model=model, sys_prompt=None, prompt=prompt)
        profile["Preference"] = generated_content["Preference"]
        save_json(profile, datafile_uid(uid))
    return

def generate_generalized_preference(is_router, client, model, preference_template_file, start_id, id_num):
    """
    Given the list of original preferences, infer generalized preferences.
    """
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    preference_template = read_json(preference_template_file)
    for uid in tqdm(uids):
        profile = read_json(datafile_uid(uid))
        prompt = prompts_for_preference_generalization(profile, preference_template)
        generated_content = query_llm_json_with_retries(is_router, client, model=model, sys_prompt=None, prompt=prompt)
        profile["Pref_generalized"] = generated_content
        save_json(profile, datafile_uid(uid))
    return


def generate_pref_init(is_router, client, model, event_template_file, start_id, id_num):
    """
    Given user profiles, life event history and original preferences, generate preference initialize events.
    """
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    event_templates = read_json(event_template_file)
    for uid in tqdm(uids):
        profile = read_json(datafile_uid(uid))
        prompt = prompts_for_pref_init_event_generation(profile, event_templates)
        generated_content = query_llm_json_with_retries(is_router, client, model=model, sys_prompt=None, prompt=prompt)
        profile["Pref_init"] = {}
        for i, p in enumerate(sorted(generated_content["Events"], key = lambda x:x["Date"])):
            profile["Pref_init"][f"Pref_{i}"] = p
        save_json(profile, datafile_uid(uid))


def gen_general_event_conversation(is_router, client, model, conversation_template_file, start_id, id_num):
    """
    Given user profiles and life event history, generate life event conversation sessions.
    """
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    conversation_template = read_json(conversation_template_file)
    for uid in tqdm(uids):
        profile = read_json(datafile_uid(uid))
        event_conversation = {}
        event_conversation_file = event_conversation_file_uid(uid)
        if os.path.exists(event_conversation_file):
            event_conversation = read_json(event_conversation_file)
        prompts_list = prompts_list_for_event_based_conversation(profile, conversation_template)
        for session in range(len(prompts_list)):
            generated_content = query_llm_json_with_retries(is_router, client, model, sys_prompt=None, prompt=prompts_list[session])
            event_conversation[str(session)] = generated_content
            save_json(event_conversation, event_conversation_file)
    return


def gen_pref_conversation(is_router, client, model, conversation_template_file, start_id, id_num, ptypes=[1,2,3,4]):
    """
    Given user profiles and preferences, generate preference expression conversation sessions.
    """
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    conversation_template = read_json(conversation_template_file)
    for uid in uids:
        profile = read_json(datafile_uid(uid))
        preferences = profile["Pref_init"]
        pref_conversation_file = pref_conversation_file_uid(uid)
        pref_conversation = {}
        if os.path.exists(pref_conversation_file):
            pref_conversation = read_json(pref_conversation_file)
        for key, pref in tqdm(preferences.items()):
            if key not in pref_conversation:
                pref_conversation[key] = {}
            for ptype in ptypes:
                prompt = prompts_for_pref_based_conversation(profile, pref, conversation_template, ptype)
                generated_content = query_llm_json_with_retries(is_router, client, model, sys_prompt=None, prompt=prompt)
                pref_conversation[key][str(ptype)] = generated_content
                save_json(pref_conversation, pref_conversation_file)
    return


def gen_random_conversation(is_router, client, model, conversation_template_file, random_conversation_file, n, restart=False):
    """
    Generate random user questions.
    """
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

def regen_random_conversation(is_router, client, model, random_conversation_file, s, n):
    """
    Given random user questions, generate complete random conversation sessions.
    """
    random_conversation = read_json(random_conversation_file)
    for i in tqdm(range(n)):
        session_key = f"session_{s + i}"
        input = []
        for round in random_conversation[session_key]:
            input.append({"role": "user", "content": round["user"]})
            generated_content = query_llm_with_retries_input(is_router, client, model, input)
            round["assistant"] = generated_content
            input.append({"role": "assistant", "content": generated_content})
        if i % 5 == 0:
            save_json(random_conversation, random_conversation_file)
    save_json(random_conversation, random_conversation_file)
    return


def generate_qa(is_router, client, model, qa_template_file, start_id, id_num, shuffle=True, prefkey="Pref_init"):
    """
    Given preference, generate 3 types of query (open-ended, MCQ, true-or-false).
    """
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    qa_template = read_json(qa_template_file)
    for uid in tqdm(uids):
        profile = read_json(datafile_uid(uid))
        pref = profile[prefkey]
        qa = {}
        qa_file = qa_file_uid(uid, prefkey)
        if os.path.exists(qa_file):
            qa = read_json(qa_file)
        for key, preference in pref.items():
            prompt = prompts_for_preference_query_answer(preference, qa_template)
            generated_content = query_llm_json_with_retries(is_router, client, model, sys_prompt=None, prompt=prompt)
            qa[key] = generated_content
        if shuffle:
            for key, item in qa.items():
                new_ca = random.choice(["A", "B", "C", "D"])
                old_ca = item["Correct_Answer"]
                if new_ca != old_ca:
                    item["MCQ_options"][old_ca], item["MCQ_options"][new_ca] = item["MCQ_options"][new_ca], item["MCQ_options"][old_ca]
                    item["Correct_Answer"] = new_ca
                qa[key] = item
        save_json(qa, qa_file)
    return


if __name__ == "__main__":
    # ------------------- init variables and input/output paths ------------------- #
    load_dotenv()
    # init LLM client
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), 
                           organization=os.getenv("OPENAI_ORG"),
                           project=os.getenv("OPENAI_PROJ"))
    openrouter_client = OpenAI(api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1")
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

    # ------------------- parse arguments ------------------- #
    parser = argparse.ArgumentParser(description="Accepts command line arguments for user ids generation.")
    parser.add_argument("-s", "--start_id", type=int, required=True, help="the start user id for generation")
    parser.add_argument("-n", "--num", type=int, required=True, help="the number of user to generate")
    args = parser.parse_args()
    start_id = args.start_id
    id_num = args.num

    print(f"start_id = {start_id}, id_num = {id_num}")
    
    selected_personas = read_json("./data/selected_personas.json")

    # ------------------- start generation pipeline ------------------- #
    start = time.time()
    print(f"START: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start))}")
    
    print("================== generate_profiles Start ==================")
    for s in range(start_id, start_id + id_num, 5):
        n = min(5, start_id + id_num - s)
        generate_profiles(IS_OPENAI, openai_client, "gpt-4.1", profile_template_file, selected_personas, s, n, output_profiles_file)
    print("================== generate_profiles Done ==================")
    
    print("================== generate_general_event Start ==================")
    generate_general_event(IS_OPENAI, openai_client, "gpt-4.1", event_template_file, output_profiles_file, start_id, id_num)
    print("================== generate_general_event Done ==================")
    
    print("================== generate_preference Start ==================")
    generate_preference(IS_OPENAI, openai_client, "gpt-4.1", preference_template_file, start_id, id_num)
    print("================== generate_preference Done ==================")
    
    print("================== generate_pref_init Start ==================")
    generate_pref_init(IS_OPENAI, openai_client, "gpt-4.1", event_template_file, start_id, id_num)
    print("================== generate_pref_init Done ==================")
    
    print("================== generate_qa Start ==================")
    generate_qa(IS_OPENAI, openai_client, "gpt-4.1", qa_template_file, start_id, id_num)
    print("================== generate_qa Done ==================")
    
    print("================== gen_general_event_conversation Start ==================")
    gen_general_event_conversation(IS_OPENAI, openai_client, "gpt-4.1", conversation_template_file, start_id, id_num)
    print("================== gen_general_event_conversation Done ==================")

    print("================== gen_pref_conversation Start ==================")
    gen_pref_conversation(IS_OPENAI, openai_client, "gpt-4.1", conversation_template_file, start_id, id_num)
    print("================== gen_pref_conversation Done ==================")

    for i in tqdm(range(20)):
        gen_random_conversation(IS_OPENAI, openai_client, "gpt-4.1-2025-04-14", conversation_template_file, random_conversation_file, 20, restart=False)
    regen_random_conversation(IS_OPENAI, openai_client, "gpt-4.1", random_conversation_file, start_id, id_num)

    print("================== generate_generalized_preference Start ==================")
    generate_generalized_preference(IS_OPENAI, openai_client, "gpt-4.1", preference_template_file, start_id, id_num)
    print("================== generate_generalized_preference Done ==================")

    print("================== generate_qa Start ==================")
    generate_qa(IS_OPENAI, openai_client, "gpt-4.1", qa_template_file, start_id, id_num, prefkey="Pref_generalized")
    print("================== generate_qa Done ==================")
    
    end = time.time()
    print(f"END: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end))}")
    print(f"TOTAL: {end - start:.2f} s")
    # ------------------- end generation pipeline ------------------- #