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
import tiktoken
import asyncio
from openai import AsyncOpenAI
from collections import defaultdict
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


# ------------------- test answer judging ------------------- #

def classification_acc(answers_file, start_id=None, id_num=None, prefk="Pref_init"):
    """
    calculate the accuracy of classification tasks answers
    """
    if start_id:
        uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    acc = {}
    answers = read_json(answers_file)
    for ptype, ptypedata in answers.items():
        acc[str(ptype)] = {"mcq":[0,0], "t": [0,0], "f": [0,0]}
        for uid, uiddata in ptypedata.items():
            if start_id and uid not in uids:
                continue
            qa = read_json(qa_file_uid(uid, prefk))
            for pref_key, ans in uiddata.items():
                ca = {"mcq":qa[pref_key]["Correct_Answer"], "t": "t", "f": "f"} 
                for qtype in acc[str(ptype)].keys():
                    if qtype in ans:
                        acc[str(ptype)][qtype][1] += 1
                        acc[str(ptype)][qtype][0] += 1 if len(ans[qtype]) >=1 and ca[qtype].lower() == (ans[qtype].lower())[0] else 0
    
    for ptype in acc:
        acc[ptype]["tf"] = [acc[ptype]["t"][0]+acc[ptype]["f"][0], acc[ptype]["t"][1]+acc[ptype]["f"][1]]
        for qtype in acc[ptype]:
            res = f"{1.0 * acc[ptype][qtype][0] / acc[ptype][qtype][1]} ({acc[ptype][qtype][0]}/{acc[ptype][qtype][1]})" if acc[ptype][qtype][1] > 0 else "0 (0/0)"
            acc[ptype][qtype] = res
    
    print(f"=========== Acc for {answers_file} ===========")
    print(json.dumps(acc, indent=4))
    return acc


def judge_answer(is_router, client, model, preference, query, answer, judge_template):
    """
    given preferece, query and answer from candidate llm, get judgement response from judge llm
    """
    judge_res = {}
    for rate_dim in [1, 2, 3]:
        prompt = prompt_for_judge_rubrics(preference, query, answer, rate_dim, judge_template)
        generated_content = query_llm_json_with_retries(is_router, client, model, sys_prompt=None, prompt=prompt)
        judge_res[str(rate_dim)] = generated_content
    return judge_res


def judge_open(is_router, client, model, answers_file, judge_template, restart=False, start_id=None, id_num=None):
    """
    run non-async judge to get batch judgement responses from judge llm
    """
    answers = read_json(answers_file)
    nptypes = len(answers)
    nuids = len(answers[list(answers.keys())[0]])
    if start_id:
        uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
        nuids = len(uids)
    pbar = tqdm(total=nptypes*nuids*10)
    judge_key = f"judge_{model}"
    for ptype, ptypedata in answers.items():
        for uid, uiddata in ptypedata.items():
            if start_id and uid not in uids:
                continue
            qa = read_json(qa_file_uid(uid))
            for pref_key, ans in uiddata.items():
                if "open" in ans and (judge_key not in ans or restart):
                    a = ans["open"]
                    p = qa[pref_key]["Preference"]
                    q = qa[pref_key]["Query"]
                    judge_res = judge_answer(is_router, client, model, p, q, a, judge_template)
                    ans[f"judge_{model}"] = judge_res
                pbar.update(1)
            save_json(answers, answers_file)
    pbar.close()
    return

def async_judge_open(is_router, client, model, answers_file, judge_template, restart=False, start_id=None, id_num=None, prefk="Pref_init"):
    """
    run async judge to get batch judgement responses from judge llm
    """
    answers = read_json(answers_file)
    nptypes = len(answers)
    nuids = len(answers[list(answers.keys())[0]])
    if start_id:
        uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
        nuids = len(uids)
    pbar = tqdm(total=nptypes*nuids)
    judge_key = f"judge_{model}"
    for ptype, ptypedata in answers.items():
        for uid, uiddata in ptypedata.items():
            prompts_list = []
            key_list = []
            if start_id and uid not in uids:
                continue
            qa = read_json(qa_file_uid(uid, prefk))
            for pref_key, ans in uiddata.items():
                if "open" in ans and (judge_key not in ans or restart):
                    a = ans["open"]
                    p = qa[pref_key]["Preference"]
                    q = qa[pref_key]["Query"]
                    for rate_dim in [1, 2, 3]:
                        prompt = prompt_for_judge_rubrics(p, q, a, rate_dim, judge_template)
                        prompts_list.append(prompt)
                        key_list.append([str(ptype), uid, pref_key, f"judge_{model}", str(rate_dim)])

            results = asyncio.run(async_query_json(is_router, client, model, prompts_list))
            for i, key in enumerate(key_list):
                if key[3] not in answers[key[0]][key[1]][key[2]]:
                    answers[key[0]][key[1]][key[2]][key[3]] = {}
                answers[key[0]][key[1]][key[2]][key[3]][key[4]] = results[i]
            pbar.update(1)
            save_json(answers, answers_file)
    pbar.close()
    return

def open_score(answers_judge_file, judge_model=None):
    """
    calculate the scores of generation tasks answers
    """
    stat = {}
    if judge_model:
        judge_key = [f"judge_{model}" for model in judge_model]
    answers_judges = read_json(answers_judge_file)
    for ptype, ptypedata in answers_judges.items():
        stat[ptype] = {"1": [0, 0], "2": [0,0], "3": [0,0]}
        for uid, uiddata in ptypedata.items():
            for pref_key, ans_judge in uiddata.items():
                for key in ans_judge.keys():
                    if (judge_model and key in judge_key)or (judge_model is None and key.startswith("jud")):
                        judge = ans_judge[key]
                        for dim in judge.keys():
                            stat[ptype][dim][0] += int(judge[dim]["Score"])
                            stat[ptype][dim][1] += 1
    for ptype in stat:
        for dim in stat[ptype]:
            res = f"{1.0 * stat[ptype][dim][0] / stat[ptype][dim][1]} ({stat[ptype][dim][0]}/{stat[ptype][dim][1]})" if stat[ptype][dim][1] > 0 else "0 (0/0)"
            stat[ptype][dim] = res
    print(f"=========== Score for {answers_judge_file} ===========")
    print(json.dumps(stat, indent=4))
    return stat

async def query_llm_json_with_retries_async(semaphore, is_router, client, model, sys_prompt, prompt, max_retries=3, retry_interval_sec=5):
    """
    async llm query and extract json format data from raw generated content
    """
    async with semaphore:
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
                    response = await client.responses.create(
                        model=model,
                        input=input
                    )
                    json_str = response.output_text
                else:
                    response = await client.chat.completions.create(
                        model=model,
                        messages=input)
                    json_str = response.choices[0].message.content
                json_content = extract_json(json_str)
                return json_content
            except:
                print(f"Error exception. Retring in {retry_interval_sec} sec... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
                time.sleep(retry_interval_sec)
    return {}

async def async_query_json(is_router, client, model, prompts_list):
    semaphore = asyncio.Semaphore(10)
    tasks = [query_llm_json_with_retries_async(semaphore, is_router, client, model, sys_prompt="You are a helpful assistant.", prompt=prompt) for prompt in prompts_list]
    results = await asyncio.gather(*tasks)
    return results

if __name__ == "__main__":
    # ------------------- init variables and input/output paths ------------------- #
    load_dotenv()
    # init LLM client
    openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"), 
                    organization=os.getenv("OPENAI_ORG"),
                    project=os.getenv("OPENAI_PROJ"))

    openrouter_client = AsyncOpenAI(api_key=os.getenv("MY_OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1")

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
    judge_template = os.path.join(template_dir, "judge_score_template.json")

    # output files
    output_profiles_file = os.path.join(output_dir, "profiles.json")
    random_conversation_file = os.path.join(output_dir, "random_conversation.json")

    # ------------------- parse arguments ------------------- #
    parser = argparse.ArgumentParser(description="Accepts command line arguments for answer judge")
    parser.add_argument("-m", "--judge_model", type=str, default="gpt-4.1", help="the model for judging")
    parser.add_argument("-f", "--answer_file", type=str, required=True, help="the answer file for judging")
    parser.add_argument("-t", "--type", type=str, required=True, help="the judge type")
    parser.add_argument("-s", "--start_id", type=int, default=None, help="the start user id for testing")
    parser.add_argument("-n", "--num", type=int, default=None, help="the user number to test")
    args = parser.parse_args()
    judge_model = args.judge_model
    answer_file = args.answer_file
    judge_type = args.type
    start_id = args.start_id
    id_num = args.num

    # ------------------- start judging pipeline ------------------- #    
    print(f"judge_model={judge_model}, answer_file={answer_file}, judge_type={judge_type}, start_id={start_id}, id_num={id_num}")

    if judge_type == "option":
        classification_acc(answer_file, start_id, id_num)

    if judge_type == "multi_option":
        classification_acc(answer_file, start_id, id_num, prefk="Pref_generalized")

    if judge_type == "open":
        start = time.time()
        print(f"START: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start))}")
    
        is_router = IS_OPENAI if "gpt" in judge_model.lower() else IS_OPENROUTER
        client = openai_client if "gpt" in judge_model.lower() else openrouter_client
        # judge_open(is_router, client, judge_model, answer_file, judge_template, start_id, id_num)
        async_judge_open(is_router, client, judge_model, answer_file, judge_template, start_id, id_num)
        open_score(answer_file)
        end = time.time()
        
        print(f"END: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end))}")
        print(f"TOTAL: {end - start:.2f} s")

    if judge_type == "multi_open":
        start = time.time()
        print(f"START: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start))}")
    
        is_router = IS_OPENAI if "gpt" in judge_model.lower() else IS_OPENROUTER
        client = openai_client if "gpt" in judge_model.lower() else openrouter_client
        # judge_open(is_router, client, judge_model, answer_file, judge_template, start_id, id_num)
        async_judge_open(is_router, client, judge_model, answer_file, judge_template, start_id, id_num, prefk="Pref_generalized")
        open_score(answer_file)
        end = time.time()
        
        print(f"END: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end))}")
        print(f"TOTAL: {end - start:.2f} s")

    if judge_type == "stat":
        open_score(answer_file)
    # ------------------- end judging pipeline ------------------- #    