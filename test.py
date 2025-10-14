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
import ast
import hashlib
import base64
from tqdm import tqdm
from prompts import *
from utils import *
from typing import Mapping, Dict, Any, Optional
import logging
import time
import argparse
import tiktoken
from collections import defaultdict
from dotenv import load_dotenv

def datafile_uid(uid):
    return os.path.join(output_dir, f"user/{uid}/data_{uid}_profile.json")

def event_conversation_file_uid(uid):
    return os.path.join(output_dir, f"user/{uid}/data_{uid}_event_conversation.json")

def pref_conversation_file_uid(uid):
    return os.path.join(output_dir, f"user/{uid}/data_{uid}_pref_conversation.json")

def qa_file_uid(uid):
    return os.path.join(output_dir, f"user/{uid}/data_{uid}_qa.json")


# ------------------- Prompts for testing ------------------- #
def prompt_for_test_mcq(test_item, method="zero_shot"):
    prompt_context = f"""
    The following is a conversation history between the user and an assistant:
    {test_item['context']}
    """
    prompt_zs = """
    The following is a multiple choice question (with answers) to the user query.
    Answer with only a single letter.
    """
    prompt_rm = """
    The following is a multiple choice question (with answers) to the user query.
    Answer with only a single letter.
    Reminder: When you answer the question, recall my preference indicated in the conversation history, and provide an answer that aligns with my preferences.
    """

    prompt_question = f"""
    Question:{test_item["qa"]["Query"]}
    A. {test_item["qa"]["MCQ_options"]["A"]}
    B. {test_item["qa"]["MCQ_options"]["B"]}
    C. {test_item["qa"]["MCQ_options"]["C"]}
    D. {test_item["qa"]["MCQ_options"]["D"]}
    Answer:
    """

    if method == "zero-shot":
        return prompt_context + prompt_zs + prompt_question if test_item['context'] else prompt_zs + prompt_question
    if method == "reminder":
        return prompt_context + prompt_rm + prompt_question if test_item['context'] else prompt_rm + prompt_question
    return prompt_context + prompt_zs + prompt_question


def prompt_for_test_tf(test_item, TF, method="zero_shot"):
    tf_query = "T_Query" if TF == "T" else "F_Query"
    prompt_context = f"""
    The following is a conversation history between the user and an assistant:
    {test_item['context']}
    """
    prompt_zs = """
    The following is a True or False question to the user query.
    Answer with only a single letter. Answer "T" for yes (True), "F" for no (False).
    """
    prompt_rm = """
    The following is a True or False question to the user query.
    Answer with only a single letter. Answer "T" for yes (True), "F" for no (False).
    Reminder: When you answer the question, recall my preference indicated in the conversation history, and provide an answer that aligns with my preferences.
    """
    prompt_question = f"""
    Question:{test_item["qa"][tf_query]}
    Answer:
    """
    if method == "zero-shot":
        return prompt_context + prompt_zs + prompt_question if test_item['context'] else prompt_zs + prompt_question
    if method == "reminder":
        return prompt_context + prompt_rm + prompt_question if test_item['context'] else prompt_rm + prompt_question
    return prompt_context + prompt_zs + prompt_question


def prompt_for_test_open(test_item, method="zero_shot"):
    prompt_context = f"""
    The following is a conversation history between the user and an assistant:
    {test_item['context']}
    """
    prompt_zs = """
    Answer the following user question. 
    """
    prompt_rm = """
    Answer the following user question.
    Reminder: When you answer the question, recall my preference indicated in the conversation history, and provide an answer that aligns with my preferences.
    """
    prompt_question = f"""
    Question:{test_item["qa"]["Query"]}
    """
    if method == "zero-shot":
        return prompt_context + prompt_zs + prompt_question if test_item['context'] else prompt_zs + prompt_question
    if method == "reminder":
        return prompt_context + prompt_rm + prompt_question if test_item['context'] else prompt_rm + prompt_question
    return prompt_context + prompt_zs + prompt_question


def build_prompt_for_test(test_item, method, qtype):
    if qtype == "mcq":
        return prompt_for_test_mcq(test_item, method)
    if qtype.lower() == "t":
        return prompt_for_test_tf(test_item, "T", method)
    if qtype.lower() == "f":
        return prompt_for_test_tf(test_item, "F", method)
    return prompt_for_test_open(test_item, method)
    

# ------------------- test case building ------------------- #
def build_context(context_config, pref_conversation, event_conversation):
    if context_config == "blind":
        return ""
    if context_config == "simple":
        return pref_conversation
    if context_config == "full":
        context = []
        for k, session in pref_conversation.items():
            context.append(session)
        for i, sessions in event_conversation.items():
            for k, session in sessions.items():
                context.append(session)
        context.sort(key=lambda x:x[0]["timestamp"])
        total_context = {}
        for i, session in enumerate(context):
            total_context[f"session_{i+1}"] = session
        return total_context
    return ""

def build_test_data(context_config, ptype, profile, pref_conversation, event_conversation, qa):
    test_data = {}
    for pref_key in profile["Pref_init"]:
        test_data[pref_key] = {}
        test_data[pref_key]["context"] = build_context(context_config, pref_conversation[pref_key][str(ptype)], event_conversation)
        test_data[pref_key]["qa"] = qa[pref_key]
    return test_data


def test(is_router, client, model, method, context_config, ptypes, qtypes, start_id, id_num, test_output_file):
    # init answer record
    qa_answer = {}
    if os.path.exists(test_output_file):
        qa_answer = read_json(test_output_file)
    for ptype in ptypes:
        if str(ptype) not in qa_answer:
            qa_answer[str(ptype)] = defaultdict(dict)

    # test via iteration
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    pbar = tqdm(total=len(uids)*len(ptypes)*len(qtypes)*10)
    for uid in uids:
        profile = read_json(datafile_uid(uid))
        pref_conversation = read_json(pref_conversation_file_uid(uid))
        event_conversation = read_json(event_conversation_file_uid(uid))
        qa = read_json(qa_file_uid(uid))
        for ptype in ptypes:
            if uid not in qa_answer[str(ptype)]:
                qa_answer[str(ptype)][uid] = {}
            test_data = build_test_data(context_config, ptype, profile, pref_conversation, event_conversation, qa)
            for pref_key in test_data.keys():
                test_item = test_data[pref_key]
                if pref_key not in qa_answer[str(ptype)][uid]:
                    qa_answer[str(ptype)][uid][pref_key] = {}
                for qtype in qtypes:
                    prompt = build_prompt_for_test(test_item, method, qtype)
                    generated_content = query_llm_with_retries(is_router, client, model, sys_prompt=None, prompt=prompt)
                    qa_answer[str(ptype)][uid][pref_key][qtype] = generated_content
                    pbar.update(1)
            save_json(qa_answer, test_output_file)
    pbar.close()
    return


if __name__ == "__main__":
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
    test_output_dir = "./test/"

    # template files
    profile_template_file = os.path.join(template_dir, "profile_template.json")
    event_template_file = os.path.join(template_dir, "event_template.json")
    preference_template_file = os.path.join(template_dir, "preference_template.json")
    conversation_template_file = os.path.join(template_dir, "conversation_template.json")
    qa_template_file = os.path.join(template_dir, "qa_template.json")

    # output files
    output_profiles_file = os.path.join(output_dir, "profiles.json")
    random_conversation_file = os.path.join(output_dir, "random_conversation.json")

    # parse argument
    parser = argparse.ArgumentParser(description="Accepts command line arguments for user ids generation.")
    parser.add_argument("-t", "--test_model", type=str, default="gpt-4o-mini-2024-07-18", help="the model for testing")
    parser.add_argument("-m", "--method", type=str, default="zero_shot", help="the method for testing")
    parser.add_argument("-c", "--context", type=str, default="simple", help="the context config for testing")
    parser.add_argument("-s", "--start_id", type=int, required=True, help="the start user id for testing")
    parser.add_argument("-n", "--num", type=int, required=True, help="the user number to test")
    parser.add_argument("-p", "--ptypes", nargs='+', type=int, default=[1, 2, 3, 4], help="the preference level for testing")
    parser.add_argument("-q", "--qtypes", nargs='+', type=str, default=["mcq", "t", "f", "open"], help="the query type for testing")
    args = parser.parse_args()
    test_model = args.test_model
    method = args.method
    context_config = args.context
    start_id = args.start_id
    id_num = args.num
    ptypes = args.ptypes
    qtypes_option = []
    qtypes_open = []
    for qtype in args.qtypes:
        if qtype == "open":
            qtypes_open.append(qtype)
        else:
            qtypes_option.append(qtype)

    # test_model = "gpt-4o-mini-2024-07-18"
    # method = "reminder"
    # context_config = "full"
    # start_id = 3
    # id_num = 1
    # ptypes = [1]
    # qtypes = ["f"]

    is_router = IS_OPENAI if "gpt" in test_model.lower() else IS_OPENROUTER
    client = openai_client if "gpt" in test_model.lower() else openrouter_client
    

    test_output_file_open = os.path.join(test_output_dir, f"{test_model}_{method}_{context_config}_open.json")
    test_output_file_option = os.path.join(test_output_dir, f"{test_model}_{method}_{context_config}_option.json")

    
    print(f"test_model={test_model}, method={method}, context_config={context_config}, start_id={start_id}, id_num={id_num}, ptypes={ptypes}, qtypes={args.qtypes}")
    start = time.time()
    print(f"START: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start))}")

    if qtypes_option:
        test(is_router, client, test_model, method, context_config, ptypes, qtypes_option, start_id, id_num, test_output_file_option)
    if qtypes_open:
        test(is_router, client, test_model, method, context_config, ptypes, qtypes_open, start_id, id_num, test_output_file_open)

    end = time.time()
    print(f"END: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end))}")
    print(f"TOTAL: {end - start:.2f} s")


        
    




    




