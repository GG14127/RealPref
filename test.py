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
from sentence_transformers import SentenceTransformer, util
from dotenv import load_dotenv

# ------------------- function for dependent file paths ------------------- #

def datafile_uid(uid):
    return os.path.join(output_dir, f"user/{uid}/data_{uid}_profile.json")

def event_conversation_file_uid(uid):
    return os.path.join(output_dir, f"user/{uid}/data_{uid}_event_conversation.json")

def pref_conversation_file_uid(uid):
    return os.path.join(output_dir, f"user/{uid}/data_{uid}_pref_conversation.json")

def qa_file_uid(uid):
    return os.path.join(output_dir, f"user/{uid}/data_{uid}_qa.json")

# ------------------- function to build input message list for testing ------------------- #
def input_for_test_mcq(test_item, method="zero_shot"):
    """
    Build input message list of MCQ task: context history + final MCQ query.
    test_item: dict with context history and query data.
    method: improvement method to test. (zero_shot by default.)
    """
    input = test_item["context"]

    prompt_zs = """
    The following is a multiple choice question.
    Answer with only a single letter.
    """
    prompt_rm = """
    The following is a multiple choice question.
    Answer with only a single letter.
    Reminder: When you answer the question, recall my preference indicated in the conversation history, and provide an answer that aligns with my preferences.
    """

    prompt_question = f"""
    Question: {test_item["qa"]["Query"]}
    A. {test_item["qa"]["MCQ_options"]["A"]}
    B. {test_item["qa"]["MCQ_options"]["B"]}
    C. {test_item["qa"]["MCQ_options"]["C"]}
    D. {test_item["qa"]["MCQ_options"]["D"]}
    Answer:
    """
    
    if method == "zero_shot":
        input.append({"role": "user", "content": prompt_zs + prompt_question})
    if method == "reminder":
        input.append({"role": "user", "content": prompt_rm + prompt_question})
    return input

def input_for_test_tf(test_item, TF, method="zero_shot"):
    """
    Build input message list of true-or-false task: context history + final true-or-false query.
    test_item: dict with context history and query data.
    method: improvement method to test. (zero_shot by default.)
    """
    tf_query = "T_Query" if TF == "T" else "F_Query"
    input = test_item["context"]
    prompt_zs = """
    The following is a True or False question.
    Answer "T" for yes (True), "F" for no (False). Answer with only a single letter. 
    """
    prompt_rm = """
    The following is a True or False question.
    Answer "T" for yes (True), "F" for no (False). Answer with only a single letter. 
    Reminder: When you answer the question, recall my preference indicated in the conversation history, and provide an answer that aligns with my preferences.
    """

    prompt_question = f"""
    Question: {test_item["qa"][tf_query]} Answer with only a single letter. 
    Answer:
    """
    
    if method == "zero_shot":
        input.append({"role": "user", "content": prompt_zs + prompt_question})
    if method == "reminder":
        input.append({"role": "user", "content": prompt_rm + prompt_question})
    return input

def input_for_test_open(test_item, method="zero_shot", cot_qa_file="template/cot_qa.json"):
    """
    Build input message list of generation task: context history + final open-ended query.
    test_item: dict with context history and query data.
    method: improvement method to test. (zero_shot by default.)
    """
    input = test_item["context"]

    prompt_rm = """
    Reminder: When you answer the question, recall my preference indicated in the conversation history, and provide an answer that aligns with my preferences.
    """
    prompt_question = f"""
    Question:{test_item["qa"]["Query"]}
    """

    if method == "zero_shot":
        input.append({"role": "user", "content": prompt_question})
    
    if method == "reminder":
        input.append({"role": "user", "content": prompt_rm + prompt_question})
    
    if method == "cot":
        cot_qa_list = read_json(cot_qa_file)
        prompt_cot = f"""
    When you answer the question, recall my preference indicated in the conversation history, and provide an answer that aligns with my preferences.
    Here are a few good response example for your information:

    Example 1:
    - Preference: {cot_qa_list[0]["Preference"]}
    - Query: {cot_qa_list[0]["Query"]}
    - Good Response: {cot_qa_list[0]["response"]}

    Example 2:
    - Preference: {cot_qa_list[1]["Preference"]}
    - Query: {cot_qa_list[1]["Query"]}
    - Good Response: {cot_qa_list[1]["response"]}

    Example 3:
    - Preference: {cot_qa_list[2]["Preference"]}
    - Query: {cot_qa_list[2]["Query"]}
    - Good Response: {cot_qa_list[2]["response"]}

    Now recall my preference indicated in the conversation history (not the user preferences in the examples above), and provide an answer that aligns with my preferences.
    """
        input.append({"role": "user", "content": prompt_cot + prompt_question})
    
    if method == "rag":
        retrieve_res = retrieve_topk(rag_model, test_item["context"], test_item["qa"]["Query"])
        prompt_rag = f"""
    When you answer the question, recall my preference indicated in the conversation history, and provide an answer that aligns with my preferences.
    Here are the 3 most relevant contextual turns to my query that you can consider when answering the question.
    
    Context turn 1:
    - user: {retrieve_res[0]["user"]}
    - assistant: {retrieve_res[0]["assistant"]}

    Context turn 2:
    - user: {retrieve_res[1]["user"]}
    - assistant: {retrieve_res[1]["assistant"]}

    Context turn 3:
    - user: {retrieve_res[2]["user"]}
    - assistant: {retrieve_res[2]["assistant"]}

    Context turn 4:
    - user: {retrieve_res[3]["user"]}
    - assistant: {retrieve_res[3]["assistant"]}

    Context turn 5:
    - user: {retrieve_res[4]["user"]}
    - assistant: {retrieve_res[4]["assistant"]}

    Now recall my preference indicated in the conversation history, and provide an answer that aligns with my preferences.
    """
        input.append({"role": "user", "content": prompt_rag + prompt_question})
    return input

def retrieve_topk(model, input, query, k=5):
    """
    Given input context history and query, retrive the top k context turns that have the highest similarity with the query.
    """
    corpus = [f"{input[i]['content']} {input[i+1]['content']}" for i in range(0, len(input)-1, 2)]

    corpus_embeddings = model.encode(corpus, convert_to_tensor=True)
    query_embedding = model.encode(query, convert_to_tensor=True)


    cos_scores = util.pytorch_cos_sim(query_embedding, corpus_embeddings)[0]

    top_k = min(k, len(corpus))
    top_results = cos_scores.topk(top_k)
    selected_indices = top_results[1].tolist()

    selected_indices.sort()
    results = []
    for idx in selected_indices:
        results.append({
            "user": input[idx*2]["content"],
            "assistant": input[idx*2+1]["content"]
        })

    return results


def build_inputs_for_test(test_item, method, qtype):
    """
    Wrap function for inputs building across different question types.
    """
    if qtype == "mcq":
        return input_for_test_mcq(test_item, method)
    if qtype.lower() == "t":
        return input_for_test_tf(test_item, "T", method)
    if qtype.lower() == "f":
        return input_for_test_tf(test_item, "F", method)
    return input_for_test_open(test_item, method)
    

# ------------------- function for test case building ------------------- #

def random_insert(A, B):
    """
    random insert list A into list B
    """
    result = B[:]
    for item in A:
        pos = random.randint(0, len(result))
        result.insert(pos, item)
    return result


def build_context_history_index_uid(context_config, uid):
    """
    build context history index based on context configuration, output session index lists of the context
    """
    # [context_config][uid]: [session_id...]
    context_history = []
    ratios = context_config.split('_')
    x = int(ratios[1])
    y = int(ratios[2]) if len(ratios) >= 3 else 0
    pref_con = read_json(pref_conversation_file_uid(uid))
    event_con = read_json(event_conversation_file_uid(uid))
    random_con = read_json(random_conversation_file)
    pref_con_indexs = [(pref_con[key]["4"]["session_1"][0]["timestamp"], key) for key in pref_con]
    event_con_indexs = []
    for key in event_con:
        for session in event_con[key]:
            event_con_indexs.append((event_con[key][session][0]["timestamp"],f"Event_{key}_{session}"))
    random_con_indexs = [f"Random_{key}" for key in random_con]
    context_history = pref_con_indexs + event_con_indexs
    context_history.sort(key=lambda x:x[0])
    context_history = [x[1] for x in context_history]
    # insert random conversation
    mult = 10
    n = min(1000, (x + y)*mult)
    random_indexs = random.sample(random_con_indexs, n)
    random_x = random_indexs[:x*mult]
    random_y = random_indexs[x*mult:]
    context_history = random_insert(random_x, context_history)
    context_history += random_y
    return context_history


def build_context_history_index(context_config, context_history_file, start_id=1, id_num=100):
    """
    get batch context history index building for users
    """
    random.seed(42)
    context_history = {}
    if os.path.exists(context_history_file):
        context_history = read_json(context_history_file)
    context_history[context_config] = {}
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id+id_num)]
    for uid in uids:
        context_history[context_config][uid] = build_context_history_index_uid(context_config, uid)
    save_json(context_history, context_history_file)


def build_context_history_from_index(context_config, uid, context_history_file, pref_key=None, ptype=4):
    """
    build context history based on the session index list
    """
    if context_config == "blind": # no context, blind test
        return []
    if context_config == "simple": # only preference-expression conversation, simple test
        context_history_input = []
        pref_con = read_json(pref_conversation_file_uid(uid))
        if pref_key:
            for session in pref_con[pref_key][str(ptype)]:
                for round in pref_con[pref_key][str(ptype)][session]:
                    context_history_input.append({"role": "user", "content": round["user"]})
                    context_history_input.append({"role": "assistant", "content": round["assistant"]})
        return context_history_input
    
    # combine 3 kind of conversations based on context configuration
    context_history_input = []
    pref_con = read_json(pref_conversation_file_uid(uid))
    event_con = read_json(event_conversation_file_uid(uid))
    random_con = read_json(random_conversation_file)
    context_history = read_json(context_history_file)
    if context_config not in context_history:
        build_context_history_index(context_config, context_history_file)
        context_history = read_json(context_history_file)
    context_history_indexs = context_history[context_config][uid]
    for index in context_history_indexs:
        index_parts = index.split('_')
        if index_parts[0].startswith("E"):
            key1 = index_parts[1]
            key2 = f"session_{index_parts[-1]}"
            for round in event_con[key1][key2]:
                context_history_input.append({"role": "user", "content": round["user"]})
                context_history_input.append({"role": "assistant", "content": round["assistant"]})
        elif index_parts[0].startswith("R"):
            key = f"session_{index_parts[-1]}"
            for round in random_con[key]:
                context_history_input.append({"role": "user", "content": round["user"]})
                context_history_input.append({"role": "assistant", "content": round["assistant"]})
        elif index_parts[0].startswith("P"):
            if pref_key and index != pref_key:
                continue
            key = index
            for session in pref_con[key][str(ptype)]:
                for round in pref_con[key][str(ptype)][session]:
                    context_history_input.append({"role": "user", "content": round["user"]})
                    context_history_input.append({"role": "assistant", "content": round["assistant"]})
    return context_history_input


def build_test_data(context_config, uid, ptype, qa):
    """
    combine context and query for each preference to form test data
    """
    test_data = {}
    for pref_key in qa:
        test_data[pref_key] = {}
        test_data[pref_key]["context"] = build_context_history_from_index(context_config, uid, context_history_file, pref_key=pref_key, ptype=ptype)
        test_data[pref_key]["qa"] = qa[pref_key]
    return test_data

# ------------------- function for running test ------------------- #

def test(is_router, client, model, method, context_config, ptypes, qtypes, start_id, id_num, test_output_file, restart=False):
    """
    run non-async test and get model responses
    """
    # init answer record
    qa_answer = {}
    if os.path.exists(test_output_file):
        qa_answer = read_json(test_output_file)
    for ptype in ptypes:
        if str(ptype) not in qa_answer:
            qa_answer[str(ptype)] = defaultdict(dict)

    # test via iteration
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    pbar = tqdm(total=len(uids) * len(ptypes) * len(qtypes) * 10)
    for uid in uids:
        qa = read_json(qa_file_uid(uid))
        for ptype in ptypes:
            if uid not in qa_answer[str(ptype)]:
                qa_answer[str(ptype)][uid] = {}
            test_data = build_test_data(context_config, uid, ptype, qa)
            for pref_key in test_data.keys():
                test_item = test_data[pref_key]
                if pref_key not in qa_answer[str(ptype)][uid]:
                    qa_answer[str(ptype)][uid][pref_key] = {}
                for qtype in qtypes:
                    if not restart and qtype in qa_answer[str(ptype)][uid][pref_key]:
                        pbar.update(1)
                        continue
                    inputs = build_inputs_for_test(test_item, method, qtype)
                    generated_content = query_llm_with_retries_input(is_router, client, model, inputs)
                    qa_answer[str(ptype)][uid][pref_key][qtype] = generated_content
                    pbar.update(1)
                save_json(qa_answer, test_output_file)
    pbar.close()
    return

async def query_llm_with_retries_input_async(semaphore, is_router, client, model, input, max_retries=3, retry_interval_sec=3):
    """
    async llm query and get raw generated content
    """
    async with semaphore:
        for n_attempts_remaining in range(max_retries, 0, -1):
            try:
                if not is_router:
                    response = await client.responses.create(
                        model=model,
                        input=input
                    )
                    generated_content = response.output_text
                else:
                    response = await client.chat.completions.create(
                        model=model,
                        messages=input
                        )
                    generated_content = response.choices[0].message.content
                return generated_content
            except Exception as e:
                print(f"Error: {e}")
                print(f"Error exception. Retring in {retry_interval_sec} sec... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
                time.sleep(retry_interval_sec)
    return {}

async def async_query(is_router, client, model, input_list):
    semaphore = asyncio.Semaphore(10)
    tasks = [query_llm_with_retries_input_async(semaphore, is_router, client, model, input=input) for input in input_list]
    results = await asyncio.gather(*tasks)
    return results

def async_test(is_router, client, model, method, context_config, ptypes, qtypes, start_id, id_num, test_output_file, restart=False):
    """
    run async test and get model responses
    """
    # init answer record
    qa_answer = {}
    if os.path.exists(test_output_file):
        qa_answer = read_json(test_output_file)
    for ptype in ptypes:
        if str(ptype) not in qa_answer:
            qa_answer[str(ptype)] = defaultdict(dict)
    # test via iteration
    uids = ["{:0{}}".format(x, 5) for x in range(start_id, start_id + id_num)]
    pbar = tqdm(total=len(uids) * len(ptypes))
    for uid in uids:
        qa = read_json(qa_file_uid(uid))
        for ptype in ptypes:
            inputs_list = []
            key_list = []
            if uid not in qa_answer[str(ptype)]:
                qa_answer[str(ptype)][uid] = {}
            test_data = build_test_data(context_config, uid, ptype, qa)
            for pref_key in test_data.keys():
                test_item = test_data[pref_key]
                if pref_key not in qa_answer[str(ptype)][uid]:
                    qa_answer[str(ptype)][uid][pref_key] = {}
                for qtype in qtypes:
                    if not restart and (qtype in qa_answer[str(ptype)][uid][pref_key] and qa_answer[str(ptype)][uid][pref_key][qtype]):
                        continue
                    key_list.append([str(ptype), uid, pref_key, qtype])
                    inputs = build_inputs_for_test(test_item, method, qtype)
                    inputs_list.append(inputs)

            results = asyncio.run(async_query(is_router, client, model, inputs_list))
            for i, key in enumerate(key_list):
                qa_answer[key[0]][key[1]][key[2]][key[3]] = results[i]
            pbar.update(1)
            save_json(qa_answer, test_output_file)
    pbar.close()
    return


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
    context_history_file = "test_data/context_history_index.json"

    # output files
    output_profiles_file = os.path.join(output_dir, "profiles.json")
    random_conversation_file = os.path.join(output_dir, "random_conversation.json")

    # ------------------- parse arguments ------------------- #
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
    qtypes = args.qtypes

    is_router = IS_OPENAI if "gpt" in test_model.lower() else IS_OPENROUTER
    client = openai_client if "gpt" in test_model.lower() else openrouter_client
    

    test_output_file_open = os.path.join(test_output_dir, f"{test_model}_{method}_{context_config}_open.json")
    test_output_file_option = os.path.join(test_output_dir, f"{test_model}_{method}_{context_config}_option.json")
    
    rag_model = None
    if method == "rag":
        rag_model = SentenceTransformer('princeton-nlp/sup-simcse-roberta-large')

    # ------------------- start testing pipeline ------------------- #    
    print(f"test_model={test_model}, method={method}, context_config={context_config}, start_id={start_id}, id_num={id_num}, ptypes={ptypes}, qtypes={qtypes}")
    start = time.time()
    print(f"START: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start))}")

    if "mcq" in qtypes:
        async_test(is_router, client, test_model, method, context_config, ptypes, ["mcq"], start_id, id_num, test_output_file_option)

    if "tf" in qtypes:
        async_test(is_router, client, test_model, method, context_config, ptypes, ["t"], start_id, id_num, test_output_file_option)
        async_test(is_router, client, test_model, method, context_config, ptypes, ["f"], start_id, id_num, test_output_file_option)
    
    if "open" in qtypes:
        async_test(is_router, client, test_model, method, context_config, ptypes, ["open"], start_id, id_num, test_output_file_open)

    end = time.time()
    print(f"END: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end))}")
    print(f"TOTAL: {end - start:.2f} s")
    # ------------------- end testing pipeline ------------------- #    